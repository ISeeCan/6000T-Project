"""Lightweight FastAPI/Uvicorn mock server mimicking Mini-SGLang HTTP/SSE & metrics."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
import uvicorn

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from benchmark.schemas import (
    ServerRequestSummary,
    ServerRunHeader,
    ServerSchedulerStep,
)

VALID_POLICIES: frozenset[str] = frozenset({"prefill_first", "quota", "decode_first"})
P0_REQUEST_SUMMARY_KEYS: tuple[str, ...] = (
    "event",
    "uid",
    "status",
    "input_tokens",
    "output_tokens",
    "max_token_gap_ms",
    "mean_token_gap_ms",
    "num_token_gaps",
)


@dataclass
class MockServerConfig:
    """Configuration for the Mini-SGLang-compatible mock server."""

    host: str = "127.0.0.1"
    port: int = 1919
    model_path: str = "Qwen/Qwen3-0.6B"
    schedule_policy: str = "prefill_first"
    prefill_quota: int | None = None
    metrics_output: Path | None = None
    max_extend_tokens: int = 512
    max_running_requests: int = 32
    max_seq_len_override: int | None = 2048
    num_pages: int | None = 16384
    cache_type: str = "radix"
    disable_overlap: bool = False
    base_prefill_ms: float = 15.0
    base_decode_ms: float = 4.0
    stall_ms: float = 25.0
    empty_chunk_every: int = 0
    fail_every: int = 0
    hang_every: int = 0
    p0_only: bool = False
    log_level: str = "warning"

    def __post_init__(self) -> None:
        if self.schedule_policy not in VALID_POLICIES:
            allowed = ", ".join(sorted(VALID_POLICIES))
            raise ValueError(f"--schedule-policy must be one of ({allowed}), got {self.schedule_policy!r}")
        if self.prefill_quota is not None and self.prefill_quota < 1:
            raise ValueError(f"--prefill-quota must be >= 1, got {self.prefill_quota}")
        if self.schedule_policy == "quota" and self.prefill_quota is None:
            raise ValueError("--prefill-quota is required when --schedule-policy is 'quota'")
        if self.max_extend_tokens < 1 or self.max_running_requests < 1:
            raise ValueError("--max-extend-tokens and --max-running-requests must be >= 1")
        if self.max_seq_len_override is not None and self.max_seq_len_override < 1:
            raise ValueError("--max-seq-len-override must be >= 1")
        if self.num_pages is not None and self.num_pages < 1:
            raise ValueError("--num-pages must be >= 1")
        if self.base_prefill_ms < 0 or self.base_decode_ms < 0 or self.stall_ms < 0:
            raise ValueError("Latency simulation flags must be >= 0")
        if self.empty_chunk_every < 0 or self.fail_every < 0 or self.hang_every < 0:
            raise ValueError("Periodic injection counts must be >= 0")


class _MockServerState:
    """In-memory request counters and buffered metrics writer for the mock server."""

    def __init__(self, config: MockServerConfig) -> None:
        self.config = config
        self.created_ts = int(time.time())
        self.http_seq = 0
        self.uid_seq = 0
        self.step_idx = 0
        self.active_requests = 0
        self.consec_prefill_count = 0
        self.shutdown_event = asyncio.Event()
        self._buffer: list[dict[str, Any]] = []
        self._metrics_initialized = False

    def next_http_seq(self) -> int:
        self.http_seq += 1
        return self.http_seq

    def next_uid(self) -> int:
        uid = self.uid_seq
        self.uid_seq += 1
        return uid

    def next_step_idx(self) -> int:
        idx = self.step_idx
        self.step_idx += 1
        return idx

    def init_metrics_file(self) -> None:
        if self.config.metrics_output is None:
            return
        policy_params = (
            {"prefill_quota": self.config.prefill_quota}
            if self.config.schedule_policy == "quota"
            else {}
        )
        header = ServerRunHeader(
            schema_version=1,
            model_path=self.config.model_path,
            schedule_policy=self.config.schedule_policy,
            prefill_quota=self.config.prefill_quota if self.config.schedule_policy == "quota" else None,
            policy_params=policy_params,
            max_extend_tokens=self.config.max_extend_tokens,
            max_running_req=self.config.max_running_requests,
            max_seq_len_override=self.config.max_seq_len_override,
            num_page_override=self.config.num_pages,
            cache_type=self.config.cache_type,
            overlap_scheduling=not self.config.disable_overlap,
        )
        self.config.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        with self.config.metrics_output.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(header.to_dict(), ensure_ascii=False) + "\n")
        self._metrics_initialized = True

    def record_step(self, phase: str, batch_tokens: int) -> None:
        if self.config.metrics_output is None or self.config.p0_only:
            return
        if phase == "prefill":
            self.consec_prefill_count += 1
        else:
            self.consec_prefill_count = 0
        step = ServerSchedulerStep(
            step_idx=self.next_step_idx(),
            ts_ns=time.perf_counter_ns(),
            phase=phase,  # type: ignore[arg-type]
            batch_size=1,
            batch_tokens=max(1, batch_tokens),
            prefill_queue_len=max(0, self.active_requests - 1) if phase == "prefill" else 0,
            decode_running_len=self.active_requests,
            consec_prefill_count=self.consec_prefill_count,
            fallback=False,
        )
        self._buffer.append(step.to_dict())

    def record_summary(self, summary: ServerRequestSummary) -> None:
        if self.config.metrics_output is None:
            return
        payload = summary.to_dict()
        if self.config.p0_only:
            payload = {key: payload[key] for key in P0_REQUEST_SUMMARY_KEYS}
        self._buffer.append(payload)

    def flush_metrics(self) -> None:
        if self.config.metrics_output is None or not self._buffer:
            return
        if not self._metrics_initialized:
            self.init_metrics_file()
        with self.config.metrics_output.open("a", encoding="utf-8", newline="\n") as fh:
            for record in self._buffer:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._buffer.clear()


def _estimate_prompt_tokens(payload: dict[str, Any]) -> int:
    messages = payload.get("messages")
    if isinstance(messages, list):
        words = sum(len(str(msg.get("content", "")).split()) for msg in messages if isinstance(msg, dict))
        return max(1, words + 8)
    prompt = payload.get("prompt")
    if isinstance(prompt, str):
        return max(1, len(prompt.split()) + 4)
    return 1


def _policy_stall_ms(config: MockServerConfig, uid: int, token_step: int) -> float:
    if config.stall_ms <= 0.0 or token_step < 2:
        return 0.0
    if config.schedule_policy == "prefill_first":
        return config.stall_ms if (uid + token_step) % 7 == 0 else 0.0
    if config.schedule_policy == "quota":
        quota = config.prefill_quota or 1
        period = quota * 4 + 3
        if token_step % period == 0:
            return config.stall_ms * min(quota, 4) / 4.0
        return 0.0
    return 0.0


def create_app(config: MockServerConfig) -> FastAPI:
    """Create the FastAPI application matching Mini-SGLang endpoints and metrics."""
    state = _MockServerState(config)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        state.init_metrics_file()
        try:
            yield
        finally:
            state.shutdown_event.set()
            state.flush_metrics()

    app = FastAPI(title="Mini-SGLang Mock Server", lifespan=lifespan)

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": config.model_path,
                    "object": "model",
                    "created": state.created_ts,
                    "owned_by": "mini-sglang",
                    "root": config.model_path,
                }
            ],
        }

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(request: Request) -> JSONResponse | StreamingResponse:
        try:
            body = await request.json()
        except Exception as exc:
            return JSONResponse(status_code=400, content={"error": {"message": f"Invalid JSON: {exc}"}})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": {"message": "Request body must be a JSON object"}})

        http_seq = state.next_http_seq()
        if config.fail_every > 0 and http_seq % config.fail_every == 0:
            return JSONResponse(
                status_code=500,
                content={
                    "error": {
                        "message": f"Injected mock HTTP 500 failure on request #{http_seq}",
                        "type": "mock_server_error",
                    }
                },
            )

        raw_max_tokens = body.get("max_tokens", 16)
        if isinstance(raw_max_tokens, bool) or not isinstance(raw_max_tokens, int) or raw_max_tokens < 1:
            return JSONResponse(
                status_code=400,
                content={"error": {"message": f"max_tokens must be a positive int, got {raw_max_tokens!r}"}},
            )
        max_tokens = raw_max_tokens
        stream = bool(body.get("stream", False))
        ignore_eos = bool(body.get("ignore_eos", False))
        input_tokens = _estimate_prompt_tokens(body)
        uid = state.next_uid()
        is_hung = config.hang_every > 0 and http_seq % config.hang_every == 0

        if not stream:
            enqueue_ts_ns = time.perf_counter_ns()
            state.active_requests += 1
            first_prefill_ts_ns: int | None = None
            first_token_ts_ns: int | None = None
            emitted_tokens = 0
            sum_gap_ms = 0.0
            max_gap_ms = 0.0
            num_gaps = 0
            prev_token_ts_ns: int | None = None
            completed = False
            try:
                if is_hung:
                    deadline = time.monotonic() + 60.0
                    while time.monotonic() < deadline and not state.shutdown_event.is_set():
                        if await request.is_disconnected():
                            break
                        await asyncio.sleep(0.05)
                    return JSONResponse(status_code=499, content={"error": {"message": "Client disconnected"}})

                first_prefill_ts_ns = time.perf_counter_ns()
                state.record_step("prefill", input_tokens)
                await asyncio.sleep(config.base_prefill_ms / 1000.0)
                for k in range(1, max_tokens + 1):
                    if k >= 2:
                        state.record_step("decode", 1)
                        decode_ms = config.base_decode_ms + _policy_stall_ms(config, uid, k)
                        await asyncio.sleep(decode_ms / 1000.0)
                    now_ns = time.perf_counter_ns()
                    emitted_tokens += 1
                    if emitted_tokens == 1:
                        first_token_ts_ns = now_ns
                    elif prev_token_ts_ns is not None:
                        gap_ms = (now_ns - prev_token_ts_ns) / 1e6
                        sum_gap_ms += gap_ms
                        max_gap_ms = max(max_gap_ms, gap_ms)
                        num_gaps += 1
                    prev_token_ts_ns = now_ns
                completed = True
                finish_reason = "length" if ignore_eos else "stop"
                content = " ".join(f"t{k}" for k in range(1, max_tokens + 1))
                return JSONResponse(
                    content={
                        "id": f"chatcmpl-{uid}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": config.model_path,
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    }
                )
            finally:
                finish_ts_ns = time.perf_counter_ns()
                state.record_summary(
                    _build_summary(
                        uid=uid,
                        status="finished" if completed else "aborted",
                        input_tokens=input_tokens,
                        output_tokens=emitted_tokens,
                        max_gap_ms=max_gap_ms,
                        sum_gap_ms=sum_gap_ms,
                        num_gaps=num_gaps,
                        enqueue_ts_ns=enqueue_ts_ns,
                        first_prefill_ts_ns=first_prefill_ts_ns,
                        first_token_ts_ns=first_token_ts_ns,
                        finish_ts_ns=finish_ts_ns,
                        p0_only=config.p0_only,
                    )
                )
                state.active_requests = max(0, state.active_requests - 1)
                if state.active_requests == 0:
                    state.flush_metrics()

        async def event_generator() -> AsyncIterator[str]:
            enqueue_ts_ns = time.perf_counter_ns()
            state.active_requests += 1
            first_prefill_ts_ns: int | None = None
            first_token_ts_ns: int | None = None
            emitted_tokens = 0
            sum_gap_ms = 0.0
            max_gap_ms = 0.0
            num_gaps = 0
            prev_token_ts_ns: int | None = None
            completed = False

            try:
                if is_hung:
                    deadline = time.monotonic() + 60.0
                    while time.monotonic() < deadline and not state.shutdown_event.is_set():
                        if await request.is_disconnected():
                            return
                        await asyncio.sleep(0.05)
                    return

                for k in range(1, max_tokens + 1):
                    if await request.is_disconnected() or state.shutdown_event.is_set():
                        return

                    if k == 1:
                        first_prefill_ts_ns = time.perf_counter_ns()
                        state.record_step("prefill", input_tokens)
                        step_ms = config.base_prefill_ms
                    else:
                        state.record_step("decode", 1)
                        step_ms = config.base_decode_ms + _policy_stall_ms(config, uid, k)

                    if step_ms > 0:
                        await asyncio.sleep(step_ms / 1000.0)
                    if await request.is_disconnected() or state.shutdown_event.is_set():
                        return

                    now_ns = time.perf_counter_ns()
                    emitted_tokens += 1
                    if emitted_tokens == 1:
                        first_token_ts_ns = now_ns
                    elif prev_token_ts_ns is not None:
                        gap_ms = (now_ns - prev_token_ts_ns) / 1e6
                        sum_gap_ms += gap_ms
                        max_gap_ms = max(max_gap_ms, gap_ms)
                        num_gaps += 1
                    prev_token_ts_ns = now_ns

                    if config.empty_chunk_every > 0 and k % config.empty_chunk_every == 0:
                        delta: dict[str, Any] = {}
                    else:
                        delta = {"content": f"t{k} "}
                        if k == 1:
                            delta["role"] = "assistant"

                    chunk_payload = {
                        "id": f"cmpl-{uid}",
                        "object": "text_completion.chunk",
                        "choices": [{"delta": delta, "index": 0, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk_payload)}\n\n"

                end_payload = {
                    "id": f"cmpl-{uid}",
                    "object": "text_completion.chunk",
                    "choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}],
                }
                yield f"data: {json.dumps(end_payload)}\n\n"
                yield "data: [DONE]\n\n"
                completed = True
            finally:
                finish_ts_ns = time.perf_counter_ns()
                state.record_summary(
                    _build_summary(
                        uid=uid,
                        status="finished" if completed else "aborted",
                        input_tokens=input_tokens,
                        output_tokens=emitted_tokens,
                        max_gap_ms=max_gap_ms,
                        sum_gap_ms=sum_gap_ms,
                        num_gaps=num_gaps,
                        enqueue_ts_ns=enqueue_ts_ns,
                        first_prefill_ts_ns=first_prefill_ts_ns,
                        first_token_ts_ns=first_token_ts_ns,
                        finish_ts_ns=finish_ts_ns,
                        p0_only=config.p0_only,
                    )
                )
                state.active_requests = max(0, state.active_requests - 1)
                if state.active_requests == 0:
                    state.flush_metrics()

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    return app


def _build_summary(
    *,
    uid: int,
    status: str,
    input_tokens: int,
    output_tokens: int,
    max_gap_ms: float,
    sum_gap_ms: float,
    num_gaps: int,
    enqueue_ts_ns: int,
    first_prefill_ts_ns: int | None,
    first_token_ts_ns: int | None,
    finish_ts_ns: int,
    p0_only: bool,
) -> ServerRequestSummary:
    if output_tokens < 2 or num_gaps == 0:
        max_token_gap_ms = None
        mean_token_gap_ms = None
        final_num_gaps = 0
    else:
        max_token_gap_ms = round(max_gap_ms, 6)
        mean_token_gap_ms = round(sum_gap_ms / num_gaps, 6)
        final_num_gaps = num_gaps

    if p0_only:
        return ServerRequestSummary(
            uid=uid,
            status=status,  # type: ignore[arg-type]
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            max_token_gap_ms=max_token_gap_ms,
            mean_token_gap_ms=mean_token_gap_ms,
            num_token_gaps=final_num_gaps,
        )

    queue_wait_ms = (
        round((first_prefill_ts_ns - enqueue_ts_ns) / 1e6, 6)
        if first_prefill_ts_ns is not None
        else None
    )
    return ServerRequestSummary(
        uid=uid,
        status=status,  # type: ignore[arg-type]
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        max_token_gap_ms=max_token_gap_ms,
        mean_token_gap_ms=mean_token_gap_ms,
        num_token_gaps=final_num_gaps,
        enqueue_ts_ns=enqueue_ts_ns,
        first_prefill_ts_ns=first_prefill_ts_ns,
        first_token_ts_ns=first_token_ts_ns,
        finish_ts_ns=finish_ts_ns,
        queue_wait_ms=queue_wait_ms,
        cached_tokens=0,
    )


def _parse_optional_int(raw: str) -> int | None:
    if raw.strip().lower() in {"none", "null"}:
        return None
    return int(raw)


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the Mini-SGLang mock server."""
    parser = argparse.ArgumentParser(description="Mock Mini-SGLang OpenAI SSE server for benchmark testing.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=1919, help="Listen port (default: 1919).")
    parser.add_argument("--model-path", default="Qwen/Qwen3-0.6B", help="Reported model ID.")
    parser.add_argument(
        "--schedule-policy",
        choices=sorted(VALID_POLICIES),
        default="prefill_first",
        help="Simulated scheduling policy (default: prefill_first).",
    )
    parser.add_argument(
        "--prefill-quota",
        type=int,
        default=None,
        help="Prefill quota K >= 1 (required when --schedule-policy quota).",
    )
    parser.add_argument(
        "--metrics-output",
        type=Path,
        default=None,
        help="Optional JSONL path for simulated server metrics.",
    )
    parser.add_argument("--max-extend-tokens", type=int, default=512)
    parser.add_argument("--max-running-requests", type=int, default=32)
    parser.add_argument("--max-seq-len-override", type=_parse_optional_int, default=2048)
    parser.add_argument("--num-pages", type=_parse_optional_int, default=16384)
    parser.add_argument("--cache-type", default="radix")
    parser.add_argument("--disable-overlap", action="store_true")

    parser.add_argument("--base-prefill-ms", type=float, default=15.0)
    parser.add_argument("--base-decode-ms", type=float, default=4.0)
    parser.add_argument("--stall-ms", type=float, default=25.0)
    parser.add_argument("--empty-chunk-every", type=int, default=0)
    parser.add_argument("--fail-every", type=int, default=0)
    parser.add_argument("--hang-every", type=int, default=0)
    parser.add_argument("--p0-only", action="store_true")
    parser.add_argument("--log-level", default="warning")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for launching the mock server."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        config = MockServerConfig(
            host=args.host,
            port=args.port,
            model_path=args.model_path,
            schedule_policy=args.schedule_policy,
            prefill_quota=args.prefill_quota,
            metrics_output=args.metrics_output,
            max_extend_tokens=args.max_extend_tokens,
            max_running_requests=args.max_running_requests,
            max_seq_len_override=args.max_seq_len_override,
            num_pages=args.num_pages,
            cache_type=args.cache_type,
            disable_overlap=args.disable_overlap,
            base_prefill_ms=args.base_prefill_ms,
            base_decode_ms=args.base_decode_ms,
            stall_ms=args.stall_ms,
            empty_chunk_every=args.empty_chunk_every,
            fail_every=args.fail_every,
            hang_every=args.hang_every,
            p0_only=args.p0_only,
            log_level=args.log_level,
        )
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    app = create_app(config)
    uvicorn.run(app, host=config.host, port=config.port, log_level=config.log_level)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
