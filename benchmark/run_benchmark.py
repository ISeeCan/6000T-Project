"""Pure-stdlib open-loop async benchmark client for Mini-SGLang and mock server."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import ssl
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlsplit

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from benchmark.schemas import (
    ClientRequestResult,
    RunMetadata,
    TraceRequest,
    read_jsonl,
    sha256_file,
    write_jsonl,
)

DEFAULT_MINISGL_COMMIT = "9a91cfafe754aa85daee49998176275667eb58f2"


@dataclass
class _StreamState:
    """Mutable per-request stream accumulator preserved across timeout cancellations."""

    server_uid: int | None = None
    http_status: int | None = None
    first_token_ts_ns: int | None = None
    prev_token_ts_ns: int | None = None
    finish_ts_ns: int | None = None
    received_token_chunks: int = 0
    client_max_chunk_gap_ns: int | None = None
    finish_reason: str | None = None
    status: str = "stream_error"
    error_msg: str | None = None
    saw_done: bool = False
    saw_terminal_chunk: bool = False
    output_parts: list[str] = field(default_factory=list)


@dataclass
class _ExecutionRecord:
    """ClientRequestResult paired with raw monotonic timestamps and optional output text."""

    result: ClientRequestResult
    send_ts_ns: int
    finish_ts_ns: int | None
    output_text: str


def _parse_base_url(base_url: str) -> tuple[str, str, int, str]:
    parsed = urlsplit(base_url)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme in {base_url!r}: expected http or https")
    if not parsed.hostname:
        raise ValueError(f"Missing hostname in --base-url {base_url!r}")
    host = parsed.hostname
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    if base_path.endswith("/v1"):
        base_path = base_path[:-3]
    return scheme, host, port, base_path


def _format_host_header(scheme: str, host: str, port: int) -> str:
    formatted_host = f"[{host}]" if ":" in host else host
    default_port = 443 if scheme == "https" else 80
    if port == default_port:
        return formatted_host
    return f"{formatted_host}:{port}"


async def _open_http_connection(
    scheme: str, host: str, port: int
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    if scheme == "https":
        ssl_ctx = ssl.create_default_context()
        return await asyncio.open_connection(host, port, ssl=ssl_ctx)
    return await asyncio.open_connection(host, port)


async def _close_writer(writer: asyncio.StreamWriter | None) -> None:
    if writer is None:
        return
    try:
        writer.close()
        await writer.wait_closed()
    except Exception:
        pass


async def read_http_head(reader: asyncio.StreamReader) -> tuple[int, dict[str, str]]:
    """Read HTTP/1.x status line and case-insensitive headers from a stream."""
    status_line = await reader.readline()
    if not status_line:
        raise EOFError("Unexpected EOF while reading HTTP status line")
    decoded_status = status_line.decode("latin-1").strip()
    parts = decoded_status.split(None, 2)
    if len(parts) < 2 or not parts[0].startswith("HTTP/"):
        raise ValueError(f"Malformed HTTP status line: {decoded_status!r}")
    status_code = int(parts[1])

    headers: dict[str, str] = {}
    while True:
        raw_header = await reader.readline()
        if not raw_header:
            raise EOFError("Unexpected EOF while reading HTTP headers")
        if raw_header in (b"\r\n", b"\n"):
            break
        decoded_header = raw_header.decode("latin-1").rstrip("\r\n")
        if ":" not in decoded_header:
            raise ValueError(f"Malformed HTTP header line: {decoded_header!r}")
        name, value = decoded_header.split(":", 1)
        key = name.strip().lower()
        val = value.strip()
        headers[key] = f"{headers[key]}, {val}" if key in headers else val

    return status_code, headers


async def iter_http_body_chunks(
    reader: asyncio.StreamReader, headers: Mapping[str, str]
) -> AsyncIterator[bytes]:
    """Decode HTTP/1.1 chunked, Content-Length, or EOF-terminated response body."""
    transfer_encoding = headers.get("transfer-encoding", "").lower()
    if "chunked" in transfer_encoding:
        while True:
            size_line = await reader.readline()
            if not size_line:
                raise EOFError("Unexpected EOF while reading chunk size")
            hex_size = size_line.split(b";", 1)[0].strip()
            if not hex_size:
                raise ValueError(f"Malformed chunk size line: {size_line!r}")
            chunk_size = int(hex_size, 16)
            if chunk_size == 0:
                while True:
                    trailer = await reader.readline()
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            data = await reader.readexactly(chunk_size)
            crlf = await reader.readline()
            if crlf not in (b"\r\n", b"\n"):
                raise ValueError(f"Malformed chunk terminator after {chunk_size} bytes: {crlf!r}")
            yield data
        return

    if "content-length" in headers:
        remaining = int(headers["content-length"])
        while remaining > 0:
            chunk = await reader.read(min(remaining, 65536))
            if not chunk:
                raise EOFError(f"Unexpected EOF with {remaining} Content-Length bytes remaining")
            remaining -= len(chunk)
            yield chunk
        return

    while True:
        chunk = await reader.read(65536)
        if not chunk:
            break
        yield chunk


async def iter_sse_lines(body_chunks: AsyncIterator[bytes]) -> AsyncIterator[str]:
    """Buffer arbitrary byte chunks and yield complete LF/CRLF-terminated UTF-8 SSE lines."""
    buffer = bytearray()
    async for chunk in body_chunks:
        buffer.extend(chunk)
        while True:
            nl_idx = buffer.find(b"\n")
            if nl_idx == -1:
                break
            raw_line = bytes(buffer[:nl_idx])
            del buffer[: nl_idx + 1]
            if raw_line.endswith(b"\r"):
                raw_line = raw_line[:-1]
            yield raw_line.decode("utf-8")

    if buffer:
        raw_line = bytes(buffer)
        if raw_line.endswith(b"\r"):
            raw_line = raw_line[:-1]
        yield raw_line.decode("utf-8")


async def consume_http_sse_response(
    reader: asyncio.StreamReader,
    state: _StreamState,
    *,
    save_outputs: bool = False,
) -> None:
    """Parse HTTP/1.1 response + SSE chat completion stream into _StreamState."""
    status_code, headers = await read_http_head(reader)
    state.http_status = status_code

    if status_code != 200:
        err_bytes = bytearray()
        async for chunk in iter_http_body_chunks(reader, headers):
            err_bytes.extend(chunk)
            if len(err_bytes) >= 1024:
                break
        snippet = bytes(err_bytes).decode("utf-8", errors="replace").strip()[:300]
        state.status = "http_error"
        state.error_msg = f"HTTP {status_code}: {snippet}" if snippet else f"HTTP {status_code}"
        return

    async for line in iter_sse_lines(iter_http_body_chunks(reader, headers)):
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue

        payload_str = line[5:].strip()
        if payload_str == "[DONE]":
            state.saw_done = True
            state.finish_ts_ns = time.perf_counter_ns()
            break

        chunk = json.loads(payload_str)
        if not isinstance(chunk, dict):
            raise ValueError(f"Expected JSON object in SSE data line, got {type(chunk).__name__}")

        if state.server_uid is None and chunk.get("id") is not None:
            raw_id = str(chunk["id"])
            if "-" in raw_id:
                try:
                    state.server_uid = int(raw_id.rsplit("-", 1)[-1])
                except ValueError:
                    pass

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            continue

        finish_reason = choice.get("finish_reason")
        if finish_reason is None:
            now_ns = time.perf_counter_ns()
            state.received_token_chunks += 1
            if state.received_token_chunks == 1:
                state.first_token_ts_ns = now_ns
            elif state.prev_token_ts_ns is not None:
                gap_ns = now_ns - state.prev_token_ts_ns
                if state.client_max_chunk_gap_ns is None or gap_ns > state.client_max_chunk_gap_ns:
                    state.client_max_chunk_gap_ns = gap_ns
            state.prev_token_ts_ns = now_ns

            if save_outputs:
                delta = choice.get("delta")
                if isinstance(delta, dict):
                    content = delta.get("content")
                    if isinstance(content, str) and content:
                        state.output_parts.append(content)
        else:
            state.finish_reason = str(finish_reason)
            state.saw_terminal_chunk = True

    if state.saw_done or state.saw_terminal_chunk:
        if state.finish_ts_ns is None:
            state.finish_ts_ns = time.perf_counter_ns()
        state.status = "ok"
    else:
        state.status = "stream_error"
        state.error_msg = "Stream ended before [DONE] or terminal finish_reason"


async def fetch_model_id(base_url: str, timeout_s: float = 10.0) -> str:
    """Query GET /v1/models as a health check and return the primary served model ID."""
    scheme, host, port, base_path = _parse_base_url(base_url)
    host_header = _format_host_header(scheme, host, port)
    path = f"{base_path}/v1/models"

    async def _do_fetch() -> str:
        writer: asyncio.StreamWriter | None = None
        try:
            reader, writer = await _open_http_connection(scheme, host, port)
            req_bytes = (
                f"GET {path} HTTP/1.1\r\n"
                f"Host: {host_header}\r\n"
                "Accept: application/json\r\n"
                "Connection: close\r\n"
                "\r\n"
            ).encode("ascii")
            writer.write(req_bytes)
            await writer.drain()

            status_code, headers = await read_http_head(reader)
            chunks = bytearray()
            async for chunk in iter_http_body_chunks(reader, headers):
                chunks.extend(chunk)
            body_text = bytes(chunks).decode("utf-8", errors="replace")
            if status_code != 200:
                raise RuntimeError(f"GET {path} failed with HTTP {status_code}: {body_text[:300]}")
            payload = json.loads(body_text)
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, list) or not data or not isinstance(data[0], dict):
                raise RuntimeError(f"Unexpected /v1/models payload: {body_text[:300]}")
            model_id = data[0].get("id")
            if not isinstance(model_id, str) or not model_id:
                raise RuntimeError(f"Missing model id in /v1/models payload: {body_text[:300]}")
            return model_id
        finally:
            await _close_writer(writer)

    return await asyncio.wait_for(_do_fetch(), timeout=timeout_s)


async def _send_streaming_request(
    req: TraceRequest,
    *,
    base_url: str,
    model: str,
    t0_ns: int,
    timeout_s: float,
    save_outputs: bool,
    ignore_eos: bool = True,
) -> _ExecutionRecord:
    target_ns = t0_ns + int(req.arrival_offset_s * 1_000_000_000)
    wait_s = (target_ns - time.perf_counter_ns()) / 1e9
    if wait_s > 0.0:
        await asyncio.sleep(wait_s)

    send_ts_ns = time.perf_counter_ns()
    actual_send_s = max(0.0, (send_ts_ns - t0_ns) / 1e9)
    dispatch_jitter_ms = (actual_send_s - req.arrival_offset_s) * 1000.0

    scheme, host, port, base_path = _parse_base_url(base_url)
    host_header = _format_host_header(scheme, host, port)
    endpoint = f"{base_path}/v1/chat/completions"
    body_bytes = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": req.prompt}],
            "max_tokens": req.max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "ignore_eos": ignore_eos,
            "stream": True,
        },
        ensure_ascii=False,
    ).encode("utf-8")

    raw_request = (
        f"POST {endpoint} HTTP/1.1\r\n"
        f"Host: {host_header}\r\n"
        "Content-Type: application/json\r\n"
        "Accept: text/event-stream\r\n"
        f"Content-Length: {len(body_bytes)}\r\n"
        "Connection: close\r\n"
        "\r\n"
    ).encode("ascii") + body_bytes

    state = _StreamState()

    async def _run_http_exchange() -> None:
        writer: asyncio.StreamWriter | None = None
        try:
            reader, writer = await _open_http_connection(scheme, host, port)
            writer.write(raw_request)
            await writer.drain()
            await consume_http_sse_response(reader, state, save_outputs=save_outputs)
        finally:
            await _close_writer(writer)

    try:
        await asyncio.wait_for(_run_http_exchange(), timeout=timeout_s)
    except TimeoutError:
        state.status = "timeout"
        state.finish_ts_ns = None
        state.error_msg = f"Request timed out after {timeout_s}s"
    except Exception as exc:
        state.status = "stream_error"
        state.finish_ts_ns = None
        state.error_msg = f"{type(exc).__name__}: {exc}"[:300]

    ttft_ms = (
        round((state.first_token_ts_ns - send_ts_ns) / 1e6, 6)
        if state.first_token_ts_ns is not None
        else None
    )
    completion_latency_ms = (
        round((state.finish_ts_ns - send_ts_ns) / 1e6, 6)
        if (state.status == "ok" and state.finish_ts_ns is not None)
        else None
    )
    client_max_chunk_gap_ms = (
        round(state.client_max_chunk_gap_ns / 1e6, 6)
        if (state.received_token_chunks >= 2 and state.client_max_chunk_gap_ns is not None)
        else None
    )

    result = ClientRequestResult(
        req_id=req.req_id,
        server_uid=state.server_uid,
        request_class=req.request_class,
        scheduled_arrival_s=req.arrival_offset_s,
        actual_send_s=round(actual_send_s, 6),
        dispatch_jitter_ms=round(dispatch_jitter_ms, 6),
        ttft_ms=ttft_ms,
        completion_latency_ms=completion_latency_ms,
        target_input_tokens=req.target_input_tokens,
        max_tokens=req.max_tokens,
        received_token_chunks=state.received_token_chunks,
        client_max_chunk_gap_ms=client_max_chunk_gap_ms,
        status=state.status,  # type: ignore[arg-type]
        http_status=state.http_status,
        finish_reason=state.finish_reason,
        error_msg=state.error_msg,
    )
    return _ExecutionRecord(
        result=result,
        send_ts_ns=send_ts_ns,
        finish_ts_ns=state.finish_ts_ns if state.status == "ok" else None,
        output_text="".join(state.output_parts),
    )


def _load_trace_sidecar(trace_path: Path) -> dict[str, Any]:
    meta_path = (
        trace_path.with_suffix(".meta.json")
        if trace_path.suffix == ".jsonl"
        else Path(f"{trace_path}.meta.json")
    )
    if not meta_path.is_file():
        return {}
    try:
        parsed = json.loads(meta_path.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def _detect_git_commit(repo_dir: Path) -> str:
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if rev.returncode != 0:
            return "unknown"
        commit = rev.stdout.strip()
        if not commit:
            return "unknown"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if dirty.returncode == 0 and dirty.stdout.strip():
            return f"{commit}-dirty"
        return commit
    except Exception:
        return "unknown"


def _parse_optional_int(raw: str) -> int | None:
    if raw.strip().lower() in {"none", "null"}:
        return None
    return int(raw)


async def run_benchmark(
    *,
    base_url: str,
    trace_path: Path,
    output_dir: Path,
    warmup_trace_path: Path | None = None,
    model: str | None = None,
    timeout_s: float = 120.0,
    save_outputs: bool = False,
    ignore_eos: bool = True,
    run_id: str | None = None,
    workload: str | None = None,
    arrival_pattern: str | None = None,
    arrival_rate_rps: float | None = None,
    policy: str = "prefill_first",
    quota_k: int | None = None,
    instrumented: bool = False,
    repeat_id: int = 1,
    minisgl_commit: str = DEFAULT_MINISGL_COMMIT,
    gpu_name: str | None = None,
    max_extend_tokens: int | None = None,
    max_running_req: int | None = None,
    max_seq_len_override: int | None = None,
    num_page_override: int | None = None,
    cache_type: str | None = None,
    overlap_scheduling: bool = True,
) -> tuple[list[ClientRequestResult], RunMetadata]:
    """Execute optional warm-up then open-loop measured trace replay and write run artifacts."""
    if timeout_s <= 0:
        raise ValueError(f"--timeout-s must be > 0, got {timeout_s}")
    if repeat_id < 1:
        raise ValueError(f"--repeat-id must be >= 1, got {repeat_id}")
    if policy == "quota" and (quota_k is None or quota_k < 1):
        raise ValueError("--quota-k (>= 1) is required when --policy is 'quota'")
    if quota_k is not None and quota_k < 1:
        raise ValueError(f"--quota-k must be >= 1, got {quota_k}")

    measured_requests = read_jsonl(trace_path, TraceRequest)
    if not measured_requests:
        raise ValueError(f"Measured trace is empty: {trace_path}")

    sidecar = _load_trace_sidecar(trace_path)
    warmup_requests = read_jsonl(warmup_trace_path, TraceRequest) if warmup_trace_path else []

    served_model = await fetch_model_id(base_url, timeout_s=min(timeout_s, 15.0))
    active_model = served_model if model is None else model

    warmup_ok = 0
    if warmup_requests:
        warmup_t0_ns = time.perf_counter_ns()
        warmup_records = await asyncio.gather(
            *(
                _send_streaming_request(
                    req,
                    base_url=base_url,
                    model=active_model,
                    t0_ns=warmup_t0_ns,
                    timeout_s=timeout_s,
                    save_outputs=False,
                    ignore_eos=ignore_eos,
                )
                for req in warmup_requests
            )
        )
        warmup_ok = sum(1 for rec in warmup_records if rec.result.status == "ok")
        warmup_failures = [rec.result for rec in warmup_records if rec.result.status != "ok"]
        if warmup_failures:
            first_fail = warmup_failures[0]
            detail = first_fail.error_msg or f"status={first_fail.status}, http_status={first_fail.http_status}"
            raise RuntimeError(
                f"Warm-up failed for {len(warmup_failures)}/{len(warmup_records)} requests; "
                f"first error ({first_fail.req_id}): {detail}"
            )

    start_utc = datetime.now(timezone.utc).isoformat()
    t0_ns = time.perf_counter_ns()
    records = await asyncio.gather(
        *(
            _send_streaming_request(
                req,
                base_url=base_url,
                model=active_model,
                t0_ns=t0_ns,
                timeout_s=timeout_s,
                save_outputs=save_outputs,
                ignore_eos=ignore_eos,
            )
            for req in measured_requests
        )
    )
    end_utc = datetime.now(timezone.utc).isoformat()

    results = [rec.result for rec in records]
    ok_finishes = [rec.finish_ts_ns for rec in records if rec.result.status == "ok" and rec.finish_ts_ns is not None]
    all_sends = [rec.send_ts_ns for rec in records]
    makespan_s = (
        round((max(ok_finishes) - min(all_sends)) / 1e9, 6)
        if (ok_finishes and all_sends)
        else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "client_results.jsonl", results)

    if save_outputs:
        output_rows = [
            {
                "req_id": rec.result.req_id,
                "server_uid": rec.result.server_uid,
                "status": rec.result.status,
                "output_text": rec.output_text,
            }
            for rec in records
        ]
        write_jsonl(output_dir / "outputs.jsonl", output_rows)

    resolved_workload = workload or sidecar.get("workload") or "custom"
    resolved_pattern = arrival_pattern or sidecar.get("arrival_pattern") or measured_requests[0].arrival_pattern
    resolved_rps = arrival_rate_rps if arrival_rate_rps is not None else sidecar.get("arrival_rate_rps")
    tokenizer_mode = str(sidecar.get("tokenizer_mode") or "unknown")
    policy_params: dict[str, Any] = {"prefill_quota": quota_k} if policy == "quota" else {}

    repo_root = Path(__file__).resolve().parents[1]
    metadata = RunMetadata(
        run_id=run_id or output_dir.name,
        git_commit=_detect_git_commit(repo_root),
        minisgl_commit=minisgl_commit,
        hardware={
            "os": platform.system(),
            "platform": platform.platform(),
            "python_version": platform.python_version(),
            "gpu": gpu_name,
        },
        experiment={
            "workload": resolved_workload,
            "arrival_pattern": resolved_pattern,
            "arrival_rate_rps": resolved_rps,
            "policy": policy,
            "quota_k": quota_k if policy == "quota" else None,
            "policy_params": policy_params,
            "instrumented": instrumented,
            "repeat_id": repeat_id,
        },
        sampling={
            "temperature": 0.0,
            "top_k": 1,
            "ignore_eos": ignore_eos,
            "stream": True,
            "request_timeout_s": timeout_s,
        },
        server_config={
            "base_url": base_url,
            "model": active_model,
            "max_extend_tokens": max_extend_tokens,
            "max_running_req": max_running_req,
            "max_seq_len_override": max_seq_len_override,
            "num_page_override": num_page_override,
            "cache_type": cache_type,
            "overlap_scheduling": overlap_scheduling,
        },
        trace={
            "path": str(trace_path),
            "sha256": sha256_file(trace_path),
            "num_requests": len(measured_requests),
            "warmup_path": str(warmup_trace_path) if warmup_trace_path else None,
            "warmup_requests": len(warmup_requests),
            "warmup_ok": warmup_ok,
            "tokenizer_mode": tokenizer_mode,
        },
        timing={
            "start_utc": start_utc,
            "end_utc": end_utc,
            "makespan_s": makespan_s,
        },
    )
    meta_path = output_dir / "metadata.json"
    with meta_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(metadata.to_dict(), indent=2, ensure_ascii=False) + "\n")

    return results, metadata


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for open-loop benchmark execution."""
    parser = argparse.ArgumentParser(description="Open-loop async HTTP/SSE benchmark replay client.")
    parser.add_argument("--base-url", default="http://127.0.0.1:1919", help="Server base URL.")
    parser.add_argument("--trace", required=True, type=Path, help="Frozen measured trace JSONL path.")
    parser.add_argument("--warmup-trace", type=Path, default=None, help="Optional warm-up trace JSONL path.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for run artifacts.")
    parser.add_argument("--model", default=None, help="Override model ID (defaults to /v1/models).")
    parser.add_argument("--timeout-s", type=float, default=120.0, help="Per-request timeout in seconds.")
    parser.add_argument("--save-outputs", action="store_true", help="Save generated text to outputs.jsonl.")
    parser.add_argument(
        "--allow-eos",
        action="store_true",
        help="Allow early EOS termination (sets ignore_eos=False instead of True).",
    )

    parser.add_argument("--run-id", default=None, help="Optional run identifier (default: output dir name).")
    parser.add_argument("--workload", default=None, help="Workload label override.")
    parser.add_argument("--arrival-pattern", default=None, help="Arrival pattern label override.")
    parser.add_argument("--arrival-rate-rps", type=float, default=None, help="Arrival rate RPS override.")
    parser.add_argument("--policy", default="prefill_first", help="Scheduling policy label.")
    parser.add_argument("--quota-k", type=int, default=None, help="Prefill quota K (for quota policy).")
    parser.add_argument("--instrumented", action="store_true", help="Mark run as server-instrumented.")
    parser.add_argument("--repeat-id", type=int, default=1, help="Repetition index (default: 1).")
    parser.add_argument("--minisgl-commit", default=DEFAULT_MINISGL_COMMIT)
    parser.add_argument("--gpu-name", default=None, help="Optional GPU model string for metadata.")

    parser.add_argument("--max-extend-tokens", type=int, default=None)
    parser.add_argument("--max-running-req", type=int, default=None)
    parser.add_argument("--max-seq-len-override", type=_parse_optional_int, default=None)
    parser.add_argument("--num-page-override", type=_parse_optional_int, default=None)
    parser.add_argument("--cache-type", default=None)
    parser.add_argument("--disable-overlap", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for open-loop benchmark execution."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    results, metadata = asyncio.run(
        run_benchmark(
            base_url=args.base_url,
            trace_path=args.trace,
            output_dir=args.output_dir,
            warmup_trace_path=args.warmup_trace,
            model=args.model,
            timeout_s=args.timeout_s,
            save_outputs=args.save_outputs,
            ignore_eos=not args.allow_eos,
            run_id=args.run_id,
            workload=args.workload,
            arrival_pattern=args.arrival_pattern,
            arrival_rate_rps=args.arrival_rate_rps,
            policy=args.policy,
            quota_k=args.quota_k,
            instrumented=args.instrumented,
            repeat_id=args.repeat_id,
            minisgl_commit=args.minisgl_commit,
            gpu_name=args.gpu_name,
            max_extend_tokens=args.max_extend_tokens,
            max_running_req=args.max_running_req,
            max_seq_len_override=args.max_seq_len_override,
            num_page_override=args.num_page_override,
            cache_type=args.cache_type,
            overlap_scheduling=not args.disable_overlap,
        )
    )

    ok_results = [r for r in results if r.status == "ok"]
    ttfts = [r.ttft_ms for r in ok_results if r.ttft_ms is not None]
    mean_ttft = f"{sum(ttfts) / len(ttfts):.2f}" if ttfts else "N/A"
    makespan_val = metadata.timing.get("makespan_s")
    makespan_str = f"{makespan_val:.3f}" if isinstance(makespan_val, (int, float)) else "N/A"
    print(
        f"Benchmark finished: ok={len(ok_results)}/{len(results)}, "
        f"makespan_s={makespan_str}, mean_ttft_ms={mean_ttft}, output_dir={args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
