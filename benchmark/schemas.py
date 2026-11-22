"""Typed dataclasses and JSONL helpers for DSAA 6000T Team-11 benchmarks."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Literal, Self, TypeVar, overload

T = TypeVar("T")

RequestClass = Literal["short", "long", "warmup", "sanity"]
ClientStatus = Literal["ok", "timeout", "http_error", "stream_error"]
ServerRequestStatus = Literal["finished", "aborted"]
SchedulerPhase = Literal["prefill", "decode"]

VALID_REQUEST_CLASSES: frozenset[str] = frozenset({"short", "long", "warmup", "sanity"})
VALID_CLIENT_STATUSES: frozenset[str] = frozenset({"ok", "timeout", "http_error", "stream_error"})
VALID_SERVER_REQUEST_STATUSES: frozenset[str] = frozenset({"finished", "aborted"})
VALID_SCHEDULER_PHASES: frozenset[str] = frozenset({"prefill", "decode"})


def _require_mapping(data: Any, cls_name: str) -> Mapping[str, Any]:
    if not isinstance(data, Mapping):
        raise ValueError(f"{cls_name}.from_dict expected a mapping, got {type(data).__name__}")
    return data


def _require_key(data: Mapping[str, Any], key: str, cls_name: str) -> Any:
    if key not in data:
        raise ValueError(f"Missing required field {key!r} for {cls_name}")
    return data[key]


def _require_str(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Field {name!r} must be a str, got {type(value).__name__}")
    if not allow_empty and not value.strip():
        raise ValueError(f"Field {name!r} must be a non-empty string")
    return value


def _optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Field {name!r} must be a str or None, got {type(value).__name__}")
    return value


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"Field {name!r} must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: Any, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Field {name!r} must be an int, got {type(value).__name__}")
    if min_value is not None and value < min_value:
        raise ValueError(f"Field {name!r} must be >= {min_value}, got {value}")
    return value


def _optional_int(value: Any, name: str, *, min_value: int | None = None) -> int | None:
    if value is None:
        return None
    return _require_int(value, name, min_value=min_value)


def _require_float(value: Any, name: str, *, min_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Field {name!r} must be a float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"Field {name!r} must be finite, got {value!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"Field {name!r} must be >= {min_value}, got {out}")
    return out


def _optional_float(value: Any, name: str, *, min_value: float | None = None) -> float | None:
    if value is None:
        return None
    return _require_float(value, name, min_value=min_value)


def _require_dict(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Field {name!r} must be a dict, got {type(value).__name__}")
    return dict(value)


def _require_choice(value: Any, name: str, choices: frozenset[str]) -> str:
    text = _require_str(value, name)
    if text not in choices:
        allowed = ", ".join(sorted(choices))
        raise ValueError(f"Field {name!r} must be one of ({allowed}), got {text!r}")
    return text


@dataclass
class TraceRequest:
    """Single frozen request entry in a benchmark input trace JSONL file."""

    req_id: str
    arrival_offset_s: float
    prompt: str
    target_input_tokens: int
    max_tokens: int
    request_class: RequestClass
    arrival_pattern: str = "poisson"
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.req_id = _require_str(self.req_id, "req_id")
        self.arrival_offset_s = _require_float(self.arrival_offset_s, "arrival_offset_s", min_value=0.0)
        self.prompt = _require_str(self.prompt, "prompt")
        self.target_input_tokens = _require_int(self.target_input_tokens, "target_input_tokens", min_value=1)
        self.max_tokens = _require_int(self.max_tokens, "max_tokens", min_value=1)
        self.request_class = _require_choice(  # type: ignore[assignment]
            self.request_class, "request_class", VALID_REQUEST_CLASSES
        )
        self.arrival_pattern = _require_str(self.arrival_pattern, "arrival_pattern")
        self.extra = _require_dict(self.extra, "extra")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Deserialize and validate a TraceRequest from a mapping."""
        d = _require_mapping(data, cls.__name__)
        raw_extra = d.get("extra")
        return cls(
            req_id=_require_key(d, "req_id", cls.__name__),
            arrival_offset_s=_require_key(d, "arrival_offset_s", cls.__name__),
            prompt=_require_key(d, "prompt", cls.__name__),
            target_input_tokens=_require_key(d, "target_input_tokens", cls.__name__),
            max_tokens=_require_key(d, "max_tokens", cls.__name__),
            request_class=_require_key(d, "request_class", cls.__name__),
            arrival_pattern=d.get("arrival_pattern", "poisson"),
            extra={} if raw_extra is None else _require_dict(raw_extra, "extra"),
        )


@dataclass
class ClientRequestResult:
    """Per-request client-observed measurement recorded to client_results.jsonl."""

    req_id: str
    server_uid: int | None
    request_class: str
    scheduled_arrival_s: float
    actual_send_s: float
    dispatch_jitter_ms: float
    ttft_ms: float | None
    completion_latency_ms: float | None
    target_input_tokens: int
    max_tokens: int
    received_token_chunks: int
    client_max_chunk_gap_ms: float | None
    status: ClientStatus
    http_status: int | None
    finish_reason: str | None
    error_msg: str | None

    def __post_init__(self) -> None:
        self.req_id = _require_str(self.req_id, "req_id")
        self.server_uid = _optional_int(self.server_uid, "server_uid", min_value=0)
        self.request_class = _require_str(self.request_class, "request_class")
        self.scheduled_arrival_s = _require_float(
            self.scheduled_arrival_s, "scheduled_arrival_s", min_value=0.0
        )
        self.actual_send_s = _require_float(self.actual_send_s, "actual_send_s", min_value=0.0)
        self.dispatch_jitter_ms = _require_float(self.dispatch_jitter_ms, "dispatch_jitter_ms")
        self.ttft_ms = _optional_float(self.ttft_ms, "ttft_ms", min_value=0.0)
        self.completion_latency_ms = _optional_float(
            self.completion_latency_ms, "completion_latency_ms", min_value=0.0
        )
        self.target_input_tokens = _require_int(self.target_input_tokens, "target_input_tokens", min_value=1)
        self.max_tokens = _require_int(self.max_tokens, "max_tokens", min_value=1)
        self.received_token_chunks = _require_int(
            self.received_token_chunks, "received_token_chunks", min_value=0
        )
        self.client_max_chunk_gap_ms = _optional_float(
            self.client_max_chunk_gap_ms, "client_max_chunk_gap_ms", min_value=0.0
        )
        self.status = _require_choice(self.status, "status", VALID_CLIENT_STATUSES)  # type: ignore[assignment]
        self.http_status = _optional_int(self.http_status, "http_status", min_value=100)
        self.finish_reason = _optional_str(self.finish_reason, "finish_reason")
        self.error_msg = _optional_str(self.error_msg, "error_msg")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Deserialize and validate a ClientRequestResult from a mapping."""
        d = _require_mapping(data, cls.__name__)
        return cls(
            req_id=_require_key(d, "req_id", cls.__name__),
            server_uid=d.get("server_uid"),
            request_class=_require_key(d, "request_class", cls.__name__),
            scheduled_arrival_s=_require_key(d, "scheduled_arrival_s", cls.__name__),
            actual_send_s=_require_key(d, "actual_send_s", cls.__name__),
            dispatch_jitter_ms=_require_key(d, "dispatch_jitter_ms", cls.__name__),
            ttft_ms=d.get("ttft_ms"),
            completion_latency_ms=d.get("completion_latency_ms"),
            target_input_tokens=_require_key(d, "target_input_tokens", cls.__name__),
            max_tokens=_require_key(d, "max_tokens", cls.__name__),
            received_token_chunks=_require_key(d, "received_token_chunks", cls.__name__),
            client_max_chunk_gap_ms=d.get("client_max_chunk_gap_ms"),
            status=_require_key(d, "status", cls.__name__),
            http_status=d.get("http_status"),
            finish_reason=d.get("finish_reason"),
            error_msg=d.get("error_msg"),
        )


@dataclass
class RunMetadata:
    """Experiment run provenance and configuration saved to metadata.json."""

    schema_version: int = field(default=1, kw_only=True)
    run_id: str
    git_commit: str
    minisgl_commit: str
    hardware: dict[str, Any]
    experiment: dict[str, Any]
    sampling: dict[str, Any]
    server_config: dict[str, Any]
    trace: dict[str, Any]
    timing: dict[str, Any]

    def __post_init__(self) -> None:
        self.schema_version = _require_int(self.schema_version, "schema_version", min_value=1)
        self.run_id = _require_str(self.run_id, "run_id")
        self.git_commit = _require_str(self.git_commit, "git_commit", allow_empty=True)
        self.minisgl_commit = _require_str(self.minisgl_commit, "minisgl_commit", allow_empty=True)
        self.hardware = _require_dict(self.hardware, "hardware")
        self.experiment = _require_dict(self.experiment, "experiment")
        self.sampling = _require_dict(self.sampling, "sampling")
        self.server_config = _require_dict(self.server_config, "server_config")
        self.trace = _require_dict(self.trace, "trace")
        self.timing = _require_dict(self.timing, "timing")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Deserialize and validate RunMetadata from a mapping."""
        d = _require_mapping(data, cls.__name__)
        return cls(
            schema_version=d.get("schema_version", 1),
            run_id=_require_key(d, "run_id", cls.__name__),
            git_commit=_require_key(d, "git_commit", cls.__name__),
            minisgl_commit=_require_key(d, "minisgl_commit", cls.__name__),
            hardware=_require_key(d, "hardware", cls.__name__),
            experiment=_require_key(d, "experiment", cls.__name__),
            sampling=_require_key(d, "sampling", cls.__name__),
            server_config=_require_key(d, "server_config", cls.__name__),
            trace=_require_key(d, "trace", cls.__name__),
            timing=_require_key(d, "timing", cls.__name__),
        )


@dataclass
class ServerRunHeader:
    """Startup server configuration event emitted to server_metrics.jsonl."""

    event: Literal["run_header"] = field(default="run_header", kw_only=True)
    schema_version: int = field(default=1, kw_only=True)
    model_path: str
    schedule_policy: str
    prefill_quota: int | None
    policy_params: dict[str, Any]
    max_extend_tokens: int
    max_running_req: int
    max_seq_len_override: int | None
    num_page_override: int | None
    cache_type: str
    overlap_scheduling: bool

    def __post_init__(self) -> None:
        if self.event != "run_header":
            raise ValueError(f"ServerRunHeader.event must be 'run_header', got {self.event!r}")
        self.schema_version = _require_int(self.schema_version, "schema_version", min_value=1)
        self.model_path = _require_str(self.model_path, "model_path")
        self.schedule_policy = _require_str(self.schedule_policy, "schedule_policy")
        self.prefill_quota = _optional_int(self.prefill_quota, "prefill_quota", min_value=1)
        if self.schedule_policy == "quota" and self.prefill_quota is None:
            raise ValueError("ServerRunHeader.prefill_quota is required when schedule_policy == 'quota'")
        self.policy_params = _require_dict(self.policy_params, "policy_params")
        self.max_extend_tokens = _require_int(self.max_extend_tokens, "max_extend_tokens", min_value=1)
        self.max_running_req = _require_int(self.max_running_req, "max_running_req", min_value=1)
        self.max_seq_len_override = _optional_int(
            self.max_seq_len_override, "max_seq_len_override", min_value=1
        )
        self.num_page_override = _optional_int(self.num_page_override, "num_page_override", min_value=1)
        self.cache_type = _require_str(self.cache_type, "cache_type")
        self.overlap_scheduling = _require_bool(self.overlap_scheduling, "overlap_scheduling")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Deserialize and validate a ServerRunHeader from a mapping."""
        d = _require_mapping(data, cls.__name__)
        raw_params = d.get("policy_params")
        return cls(
            event=d.get("event", "run_header"),
            schema_version=d.get("schema_version", 1),
            model_path=_require_key(d, "model_path", cls.__name__),
            schedule_policy=_require_key(d, "schedule_policy", cls.__name__),
            prefill_quota=d.get("prefill_quota"),
            policy_params={} if raw_params is None else _require_dict(raw_params, "policy_params"),
            max_extend_tokens=_require_key(d, "max_extend_tokens", cls.__name__),
            max_running_req=_require_key(d, "max_running_req", cls.__name__),
            max_seq_len_override=d.get("max_seq_len_override"),
            num_page_override=d.get("num_page_override"),
            cache_type=_require_key(d, "cache_type", cls.__name__),
            overlap_scheduling=_require_key(d, "overlap_scheduling", cls.__name__),
        )


@dataclass
class ServerRequestSummary:
    """Per-request server instrumentation record emitted at request completion/abort."""

    event: Literal["request_summary"] = field(default="request_summary", kw_only=True)
    uid: int
    status: ServerRequestStatus
    input_tokens: int
    output_tokens: int
    max_token_gap_ms: float | None
    mean_token_gap_ms: float | None
    num_token_gaps: int
    enqueue_ts_ns: int | None = None
    first_prefill_ts_ns: int | None = None
    first_token_ts_ns: int | None = None
    finish_ts_ns: int | None = None
    queue_wait_ms: float | None = None
    cached_tokens: int | None = None

    def __post_init__(self) -> None:
        if self.event != "request_summary":
            raise ValueError(f"ServerRequestSummary.event must be 'request_summary', got {self.event!r}")
        self.uid = _require_int(self.uid, "uid", min_value=0)
        self.status = _require_choice(  # type: ignore[assignment]
            self.status, "status", VALID_SERVER_REQUEST_STATUSES
        )
        self.input_tokens = _require_int(self.input_tokens, "input_tokens", min_value=0)
        self.output_tokens = _require_int(self.output_tokens, "output_tokens", min_value=0)
        self.max_token_gap_ms = _optional_float(self.max_token_gap_ms, "max_token_gap_ms", min_value=0.0)
        self.mean_token_gap_ms = _optional_float(
            self.mean_token_gap_ms, "mean_token_gap_ms", min_value=0.0
        )
        self.num_token_gaps = _require_int(self.num_token_gaps, "num_token_gaps", min_value=0)
        self.enqueue_ts_ns = _optional_int(self.enqueue_ts_ns, "enqueue_ts_ns", min_value=0)
        self.first_prefill_ts_ns = _optional_int(
            self.first_prefill_ts_ns, "first_prefill_ts_ns", min_value=0
        )
        self.first_token_ts_ns = _optional_int(self.first_token_ts_ns, "first_token_ts_ns", min_value=0)
        self.finish_ts_ns = _optional_int(self.finish_ts_ns, "finish_ts_ns", min_value=0)
        self.queue_wait_ms = _optional_float(self.queue_wait_ms, "queue_wait_ms", min_value=0.0)
        self.cached_tokens = _optional_int(self.cached_tokens, "cached_tokens", min_value=0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Deserialize and validate a ServerRequestSummary (P0-only or P0+P1)."""
        d = _require_mapping(data, cls.__name__)
        return cls(
            event=d.get("event", "request_summary"),
            uid=_require_key(d, "uid", cls.__name__),
            status=_require_key(d, "status", cls.__name__),
            input_tokens=_require_key(d, "input_tokens", cls.__name__),
            output_tokens=_require_key(d, "output_tokens", cls.__name__),
            max_token_gap_ms=_require_key(d, "max_token_gap_ms", cls.__name__),
            mean_token_gap_ms=_require_key(d, "mean_token_gap_ms", cls.__name__),
            num_token_gaps=_require_key(d, "num_token_gaps", cls.__name__),
            enqueue_ts_ns=d.get("enqueue_ts_ns"),
            first_prefill_ts_ns=d.get("first_prefill_ts_ns"),
            first_token_ts_ns=d.get("first_token_ts_ns"),
            finish_ts_ns=d.get("finish_ts_ns"),
            queue_wait_ms=d.get("queue_wait_ms"),
            cached_tokens=d.get("cached_tokens"),
        )


@dataclass
class ServerSchedulerStep:
    """Per-batch scheduler diagnostic event emitted to server_metrics.jsonl (P1)."""

    event: Literal["scheduler_step"] = field(default="scheduler_step", kw_only=True)
    step_idx: int
    ts_ns: int
    phase: SchedulerPhase
    batch_size: int
    batch_tokens: int
    prefill_queue_len: int
    decode_running_len: int
    consec_prefill_count: int
    fallback: bool

    def __post_init__(self) -> None:
        if self.event != "scheduler_step":
            raise ValueError(f"ServerSchedulerStep.event must be 'scheduler_step', got {self.event!r}")
        self.step_idx = _require_int(self.step_idx, "step_idx", min_value=0)
        self.ts_ns = _require_int(self.ts_ns, "ts_ns", min_value=0)
        self.phase = _require_choice(self.phase, "phase", VALID_SCHEDULER_PHASES)  # type: ignore[assignment]
        self.batch_size = _require_int(self.batch_size, "batch_size", min_value=0)
        self.batch_tokens = _require_int(self.batch_tokens, "batch_tokens", min_value=0)
        self.prefill_queue_len = _require_int(self.prefill_queue_len, "prefill_queue_len", min_value=0)
        self.decode_running_len = _require_int(self.decode_running_len, "decode_running_len", min_value=0)
        self.consec_prefill_count = _require_int(
            self.consec_prefill_count, "consec_prefill_count", min_value=0
        )
        self.fallback = _require_bool(self.fallback, "fallback")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Deserialize and validate a ServerSchedulerStep from a mapping."""
        d = _require_mapping(data, cls.__name__)
        return cls(
            event=d.get("event", "scheduler_step"),
            step_idx=_require_key(d, "step_idx", cls.__name__),
            ts_ns=_require_key(d, "ts_ns", cls.__name__),
            phase=_require_key(d, "phase", cls.__name__),
            batch_size=_require_key(d, "batch_size", cls.__name__),
            batch_tokens=_require_key(d, "batch_tokens", cls.__name__),
            prefill_queue_len=_require_key(d, "prefill_queue_len", cls.__name__),
            decode_running_len=_require_key(d, "decode_running_len", cls.__name__),
            consec_prefill_count=_require_key(d, "consec_prefill_count", cls.__name__),
            fallback=_require_key(d, "fallback", cls.__name__),
        )


@overload
def read_jsonl(path: str | Path) -> list[dict[str, Any]]: ...


@overload
def read_jsonl(path: str | Path, model_cls: type[T]) -> list[T]: ...


def read_jsonl(path: str | Path, model_cls: type[T] | None = None) -> list[Any]:
    """Read a UTF-8 JSONL file into dicts or typed dataclass instances via from_dict."""
    source = Path(path)
    items: list[Any] = []
    with source.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {source}:{lineno}: {exc}") from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Expected JSON object at {source}:{lineno}, got {type(parsed).__name__}"
                )
            if model_cls is not None:
                items.append(model_cls.from_dict(parsed))  # type: ignore[attr-defined]
            else:
                items.append(parsed)
    return items


def write_jsonl(path: str | Path, records: Iterable[Any]) -> Path:
    """Write dataclass instances (via to_dict) or mappings to a UTF-8 LF JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as fh:
        for idx, record in enumerate(records):
            if hasattr(record, "to_dict") and callable(record.to_dict):
                payload = record.to_dict()
            elif isinstance(record, Mapping):
                payload = dict(record)
            else:
                raise TypeError(
                    f"Record at index {idx} must be a mapping or expose to_dict(), "
                    f"got {type(record).__name__}"
                )
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return target


def sha256_file(path: str | Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def parse_server_metrics_jsonl(
    path: str | Path,
) -> tuple[ServerRunHeader | None, list[ServerRequestSummary], list[ServerSchedulerStep]]:
    """Parse server_metrics.jsonl into (header, summaries, steps) with event validation."""
    header: ServerRunHeader | None = None
    summaries: list[ServerRequestSummary] = []
    steps: list[ServerSchedulerStep] = []

    for idx, record in enumerate(read_jsonl(path), start=1):
        event = record.get("event")
        if event == "run_header":
            if header is not None:
                raise ValueError(f"Duplicate 'run_header' event at record #{idx} in {path}")
            header = ServerRunHeader.from_dict(record)
        elif event == "request_summary":
            summaries.append(ServerRequestSummary.from_dict(record))
        elif event == "scheduler_step":
            steps.append(ServerSchedulerStep.from_dict(record))
        else:
            raise ValueError(f"Unsupported or missing event type {event!r} at record #{idx} in {path}")

    return header, summaries, steps
