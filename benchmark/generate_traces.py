"""Deterministic trace generator for DSAA 6000T Team-11 benchmarks."""

from __future__ import annotations

import argparse
from collections.abc import Callable
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

if __package__ in (None, ""):
    _repo_root = str(Path(__file__).resolve().parents[1])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from benchmark.schemas import TraceRequest, sha256_file, write_jsonl

SAFETY_MARGIN_TOKENS = 32
APPROX_CHAT_TEMPLATE_OVERHEAD = 8
_WORD_TOKEN_PATTERN = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")

# 200 distinct 3-6 letter lowercase ASCII words (each ~1 token in BPE & approx estimator).
WORD_LIST: tuple[str, ...] = (
    "able", "acid", "acre", "aged", "ally", "also", "amber", "anchor", "angel", "angle",
    "ankle", "apple", "apron", "arch", "arena", "argue", "armor", "arrow", "asset", "atlas",
    "atom", "attic", "audio", "audit", "aunt", "auto", "avid", "award", "axis", "badge",
    "baker", "ball", "band", "bank", "barn", "base", "basin", "basis", "batch", "beach",
    "beam", "bean", "bear", "beat", "bell", "belt", "bench", "berry", "bike", "bird",
    "blade", "blame", "blank", "blast", "blaze", "blend", "bless", "blind", "block", "bloom",
    "blown", "blue", "board", "boat", "body", "bold", "bolt", "bond", "bone", "book",
    "boot", "border", "born", "boss", "both", "bound", "bowl", "boxer", "brain", "brake",
    "branch", "brand", "brass", "brave", "bread", "break", "breed", "brick", "bride", "brief",
    "bright", "bring", "broad", "brook", "broom", "brown", "brush", "build", "built", "bulb",
    "bulk", "bunch", "burn", "burst", "cabin", "cable", "cache", "cage", "cake", "calm",
    "camel", "camp", "canal", "candy", "cane", "canoe", "canon", "cape", "card", "care",
    "cargo", "carry", "cart", "case", "cast", "catch", "cause", "cave", "cedar", "cell",
    "chain", "chair", "chalk", "champ", "chant", "charm", "chart", "chase", "cheap", "check",
    "cheek", "cheer", "chess", "chest", "chief", "child", "chill", "china", "chip", "chord",
    "chosen", "chunk", "cider", "cigar", "civic", "civil", "claim", "clamp", "clang", "clash",
    "class", "clay", "clean", "clear", "clerk", "click", "cliff", "climb", "cling", "clock",
    "close", "cloth", "cloud", "clown", "club", "clue", "coach", "coast", "coat", "cobalt",
    "cobra", "cocoa", "code", "coil", "coin", "cold", "collar", "color", "comet", "comic",
    "coral", "cord", "core", "cork", "corn", "cost", "couch", "could", "count", "court",
)

SANITY_PROMPTS: tuple[str, ...] = (
    "Compute 17 + 28 and reply with only the integer.",
    "Multiply 12 by 9 and reply with only the integer.",
    "Name the capital city of France in one word.",
    "Give the chemical formula for water only.",
    "State the number of days in a standard non-leap year.",
    "List the first five prime numbers separated by commas.",
    "Convert 100 degrees Celsius to Fahrenheit.",
    "Sort these four fruits alphabetically: pear, apple, mango, banana.",
    "Format key status with value ready as a single-line JSON object.",
    "Identify the planet closest to the Sun in one word.",
)


def estimate_approx_tokens(prompt: str) -> int:
    """Deterministic offline token count estimator matching chat-templated prompt length."""
    total = APPROX_CHAT_TEMPLATE_OVERHEAD
    for piece in _WORD_TOKEN_PATTERN.findall(prompt):
        if piece.isalpha():
            total += (len(piece) + 5) // 6
        elif piece.isdigit():
            total += len(piece)
        else:
            total += 1
    return total


def make_token_counter(tokenizer_path: str | None) -> tuple[str, Callable[[str], int]]:
    """Return (tokenizer_mode, count_fn), lazily importing transformers only if requested."""
    if tokenizer_path is None:
        return "approx", estimate_approx_tokens

    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "The 'transformers' package is required when --tokenizer-path is provided."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)

    def _count_hf_tokens(prompt: str) -> int:
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return len(tokenizer.encode(prompt_text))

    return "hf_exact", _count_hf_tokens


def _derive_seed(namespace: str, seed: int, workload: str) -> int:
    digest = hashlib.sha256(f"{namespace}|{seed}|{workload}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _make_unique_prefix(namespace: str, seed: int, workload: str, idx: int) -> str:
    nonce = hashlib.sha256(f"{namespace}|{seed}|{workload}|{idx}".encode("utf-8")).hexdigest()[:12]
    return f"{nonce}-{workload}-{idx:05d}: "


def _validate_range(bounds: tuple[int, int], label: str) -> tuple[int, int]:
    low, high = bounds
    if low <= 0 or high < low:
        raise ValueError(f"Invalid {label} bounds {bounds!r}: expected 0 < min <= max")
    return low, high


def _generate_poisson_arrivals(
    rng: random.Random,
    arrival_rate_rps: float,
    *,
    num_requests: int | None,
    duration_s: float | None,
) -> list[float]:
    if arrival_rate_rps <= 0:
        raise ValueError(f"arrival_rate_rps must be > 0, got {arrival_rate_rps}")
    if num_requests is not None and duration_s is not None:
        raise ValueError("num_requests and duration_s are mutually exclusive")

    if num_requests is not None:
        if num_requests <= 0:
            raise ValueError(f"num_requests must be > 0, got {num_requests}")
        offsets = [0.0]
        elapsed = 0.0
        for _ in range(1, num_requests):
            elapsed += rng.expovariate(arrival_rate_rps)
            offsets.append(round(elapsed, 6))
        return offsets

    target_duration = 60.0 if duration_s is None else duration_s
    if target_duration <= 0:
        raise ValueError(f"duration_s must be > 0, got {target_duration}")
    offsets = [0.0]
    elapsed = 0.0
    while True:
        elapsed += rng.expovariate(arrival_rate_rps)
        if elapsed >= target_duration:
            break
        offsets.append(round(elapsed, 6))
    return offsets


def _build_sized_prompt(
    prefix: str,
    input_range: tuple[int, int],
    rng: random.Random,
    count_tokens: Callable[[str], int],
) -> tuple[str, int]:
    min_input, max_input = input_range
    desired = rng.randint(min_input, max_input)
    words = [rng.choice(WORD_LIST) for _ in range(max(max_input * 2, 16))]

    def _prompt_for(n_words: int) -> str:
        return prefix + " ".join(words[:n_words])

    min_achievable = count_tokens(_prompt_for(1))
    if min_achievable > max_input:
        raise ValueError(
            f"Unique prefix alone uses {min_achievable} tokens, exceeding max_input={max_input}"
        )
    if desired < min_achievable:
        desired = min_achievable

    while count_tokens(_prompt_for(len(words))) < desired:
        words.extend(rng.choice(WORD_LIST) for _ in range(max_input))

    lo, hi = 1, len(words)
    while lo < hi:
        mid = (lo + hi) // 2
        if count_tokens(_prompt_for(mid)) < desired:
            lo = mid + 1
        else:
            hi = mid

    candidates: list[tuple[int, str, int]] = []
    for n in {max(1, lo - 1), lo}:
        text = _prompt_for(n)
        toks = count_tokens(text)
        if min_input <= toks <= max_input:
            candidates.append((abs(toks - desired), text, toks))

    if candidates:
        candidates.sort(key=lambda item: (item[0], -item[2]))
        _, best_prompt, best_tokens = candidates[0]
        return best_prompt, best_tokens

    base_n = max(1, lo - 1)
    for alt_word in WORD_LIST[:32]:
        trial_words = words[:base_n] + [alt_word]
        text = prefix + " ".join(trial_words)
        toks = count_tokens(text)
        if min_input <= toks <= max_input:
            return text, toks

    raise ValueError(
        f"Unable to size prompt within [{min_input}, {max_input}] tokens near desired={desired}"
    )


def _assign_classes(count: int, long_ratio: float, rng: random.Random) -> list[str]:
    n_long = round(count * long_ratio)
    classes = ["long"] * n_long + ["short"] * (count - n_long)
    rng.shuffle(classes)
    return classes


def generate_trace_requests(
    *,
    workload: str,
    seed: int = 42,
    arrival_rate_rps: float = 2.0,
    num_requests: int | None = None,
    duration_s: float | None = None,
    long_ratio: float = 0.25,
    short_input_range: tuple[int, int] = (64, 128),
    long_input_range: tuple[int, int] = (1024, 1536),
    output_range: tuple[int, int] = (64, 192),
    warmup_spacing_s: float = 0.2,
    warmup_max_tokens: int = 32,
    sanity_spacing_s: float = 0.1,
    sanity_max_tokens: int = 64,
    tokenizer_path: str | None = None,
    max_seq_len_override: int = 2048,
) -> tuple[list[TraceRequest], str]:
    """Generate deterministic TraceRequest entries and return (requests, tokenizer_mode)."""
    if workload not in {"short", "mixed", "warmup", "sanity"}:
        raise ValueError(f"Unsupported workload {workload!r}")

    if max_seq_len_override <= SAFETY_MARGIN_TOKENS:
        raise ValueError(
            f"max_seq_len_override ({max_seq_len_override}) must exceed safety margin ({SAFETY_MARGIN_TOKENS})"
        )
    max_total_allowed = max_seq_len_override - SAFETY_MARGIN_TOKENS

    short_min, short_max = _validate_range(short_input_range, "short_input_range")
    long_min, long_max = _validate_range(long_input_range, "long_input_range")
    out_min, out_max = _validate_range(output_range, "output_range")
    if not (0.0 <= long_ratio <= 1.0):
        raise ValueError(f"long_ratio must be in [0.0, 1.0], got {long_ratio}")
    if warmup_max_tokens <= 0 or sanity_max_tokens <= 0:
        raise ValueError("warmup_max_tokens and sanity_max_tokens must be > 0")
    if warmup_spacing_s < 0 or sanity_spacing_s < 0:
        raise ValueError("Spacing values must be >= 0")

    # Fail fast on impossible sequence bounds before loading any external tokenizer.
    if workload == "short":
        if short_max + out_max > max_total_allowed:
            raise ValueError(
                f"Short workload bounds exceed sequence safety limit: "
                f"{short_max} + {out_max} > {max_total_allowed} "
                f"(max_seq_len_override={max_seq_len_override})"
            )
    elif workload == "mixed":
        if long_ratio < 1.0 and short_max + out_max > max_total_allowed:
            raise ValueError(
                f"Mixed short bounds exceed sequence safety limit: "
                f"{short_max} + {out_max} > {max_total_allowed}"
            )
        if long_ratio > 0.0 and long_max + out_max > max_total_allowed:
            raise ValueError(
                f"Mixed long bounds exceed sequence safety limit: "
                f"{long_max} + {out_max} > {max_total_allowed}"
            )
    elif workload == "warmup":
        if duration_s is not None:
            raise ValueError("--duration-s cannot be used with 'warmup' workload")
        warmup_count = 12 if num_requests is None else num_requests
        if warmup_count <= 0:
            raise ValueError(f"num_requests must be > 0, got {warmup_count}")
        if long_ratio < 1.0 and short_max + warmup_max_tokens > max_total_allowed:
            raise ValueError(
                f"Warmup short bounds exceed max sequence limit: "
                f"{short_max} + {warmup_max_tokens} > {max_total_allowed}"
            )
        if long_ratio > 0.0 and long_max + warmup_max_tokens > max_total_allowed:
            raise ValueError(
                f"Warmup long bounds exceed max sequence limit: "
                f"{long_max} + {warmup_max_tokens} > {max_total_allowed}"
            )
    elif workload == "sanity":
        if duration_s is not None:
            raise ValueError("--duration-s cannot be used with 'sanity' workload")
        if num_requests is not None and num_requests != len(SANITY_PROMPTS):
            raise ValueError(f"'sanity' workload is fixed at {len(SANITY_PROMPTS)} requests")

    tokenizer_mode, count_tokens = make_token_counter(tokenizer_path)

    requests: list[TraceRequest] = []

    if workload == "sanity":
        for idx, prompt in enumerate(SANITY_PROMPTS):
            tok_count = count_tokens(prompt)
            if tok_count + sanity_max_tokens > max_total_allowed:
                raise ValueError(
                    f"Sanity prompt {idx} exceeds max sequence limit: "
                    f"{tok_count} + {sanity_max_tokens} > {max_total_allowed}"
                )
            requests.append(
                TraceRequest(
                    req_id=f"sanity-{idx:05d}",
                    arrival_offset_s=round(idx * sanity_spacing_s, 6),
                    prompt=prompt,
                    target_input_tokens=tok_count,
                    max_tokens=sanity_max_tokens,
                    request_class="sanity",
                    arrival_pattern="fixed",
                    extra={"index": idx},
                )
            )
        return requests, tokenizer_mode

    if workload == "warmup":
        rng = random.Random(_derive_seed("warmup", seed, workload))
        buckets = _assign_classes(warmup_count, long_ratio, rng)
        for idx, bucket in enumerate(buckets):
            in_range = (long_min, long_max) if bucket == "long" else (short_min, short_max)
            prefix = _make_unique_prefix("warmup", seed, workload, idx)
            prompt, actual_in = _build_sized_prompt(prefix, in_range, rng, count_tokens)
            if actual_in + warmup_max_tokens > max_total_allowed:
                raise ValueError(
                    f"Warmup request {idx} violates sequence limit: "
                    f"{actual_in} + {warmup_max_tokens} > {max_total_allowed}"
                )
            requests.append(
                TraceRequest(
                    req_id=f"warmup-{idx:05d}",
                    arrival_offset_s=round(idx * warmup_spacing_s, 6),
                    prompt=prompt,
                    target_input_tokens=actual_in,
                    max_tokens=warmup_max_tokens,
                    request_class="warmup",
                    arrival_pattern="fixed",
                    extra={"length_bucket": bucket},
                )
            )
        return requests, tokenizer_mode

    # Measured Poisson workloads: "short" and "mixed"
    rng = random.Random(_derive_seed("measured", seed, workload))
    offsets = _generate_poisson_arrivals(
        rng, arrival_rate_rps, num_requests=num_requests, duration_s=duration_s
    )
    classes = (
        ["short"] * len(offsets)
        if workload == "short"
        else _assign_classes(len(offsets), long_ratio, rng)
    )

    for idx, (offset_s, req_class) in enumerate(zip(offsets, classes)):
        in_range = (long_min, long_max) if req_class == "long" else (short_min, short_max)
        prefix = _make_unique_prefix("measured", seed, workload, idx)
        prompt, actual_in = _build_sized_prompt(prefix, in_range, rng, count_tokens)
        max_tokens = rng.randint(out_min, out_max)
        if actual_in + max_tokens > max_total_allowed:
            raise ValueError(
                f"Request {idx} violates sequence safety limit: "
                f"{actual_in} + {max_tokens} > {max_total_allowed}"
            )
        requests.append(
            TraceRequest(
                req_id=f"{workload}-{idx:05d}",
                arrival_offset_s=offset_s,
                prompt=prompt,
                target_input_tokens=actual_in,
                max_tokens=max_tokens,
                request_class=req_class,  # type: ignore[arg-type]
                arrival_pattern="poisson",
            )
        )

    return requests, tokenizer_mode


def _summarize_numbers(values: list[int]) -> dict[str, int | float]:
    return {
        "min": min(values),
        "max": max(values),
        "mean": round(sum(values) / len(values), 3),
        "total": sum(values),
    }


def _build_length_stats(requests: list[TraceRequest]) -> tuple[dict[str, int], dict[str, Any]]:
    class_counts: dict[str, int] = {}
    grouped: dict[str, list[TraceRequest]] = {}
    for req in requests:
        class_counts[req.request_class] = class_counts.get(req.request_class, 0) + 1
        grouped.setdefault(req.request_class, []).append(req)

    by_class: dict[str, Any] = {}
    for cls_name, items in sorted(grouped.items()):
        by_class[cls_name] = {
            "count": len(items),
            "input_tokens": _summarize_numbers([r.target_input_tokens for r in items]),
            "max_tokens": _summarize_numbers([r.max_tokens for r in items]),
            "total_tokens": _summarize_numbers([r.target_input_tokens + r.max_tokens for r in items]),
        }

    stats: dict[str, Any] = {
        "input_tokens": _summarize_numbers([r.target_input_tokens for r in requests]),
        "max_tokens": _summarize_numbers([r.max_tokens for r in requests]),
        "total_tokens": _summarize_numbers([r.target_input_tokens + r.max_tokens for r in requests]),
        "by_class": by_class,
    }
    return class_counts, stats


def meta_path_for(trace_path: str | Path) -> Path:
    """Return the sidecar .meta.json path corresponding to a trace JSONL path."""
    path = Path(trace_path)
    if path.suffix == ".jsonl":
        return path.with_suffix(".meta.json")
    return Path(f"{path}.meta.json")


def write_trace_bundle(
    output_path: str | Path,
    requests: list[TraceRequest],
    *,
    workload: str,
    seed: int,
    tokenizer_mode: str,
    tokenizer_path: str | None,
    arrival_rate_rps: float | None,
    requested_num_requests: int | None,
    requested_duration_s: float | None,
    max_seq_len_override: int,
    extra_config: dict[str, Any] | None = None,
) -> tuple[Path, Path, dict[str, Any]]:
    """Write trace JSONL and sidecar .meta.json; return (trace_path, meta_path, meta_dict)."""
    trace_path = write_jsonl(output_path, requests)
    digest = sha256_file(trace_path)
    class_counts, length_stats = _build_length_stats(requests)

    meta: dict[str, Any] = {
        "schema_version": 1,
        "workload": workload,
        "seed": seed,
        "tokenizer_mode": tokenizer_mode,
        "tokenizer_path": tokenizer_path,
        "arrival_pattern": requests[0].arrival_pattern if requests else "poisson",
        "arrival_rate_rps": arrival_rate_rps,
        "requested_num_requests": requested_num_requests,
        "requested_duration_s": requested_duration_s,
        "num_requests": len(requests),
        "duration_s": requests[-1].arrival_offset_s if requests else 0.0,
        "max_seq_len_override": max_seq_len_override,
        "safety_margin_tokens": SAFETY_MARGIN_TOKENS,
        "max_total_tokens_allowed": max_seq_len_override - SAFETY_MARGIN_TOKENS,
        "trace_file": trace_path.name,
        "sha256": digest,
        "class_counts": class_counts,
        "length_stats": length_stats,
        "config": extra_config or {},
    }

    sidecar_path = meta_path_for(trace_path)
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    with sidecar_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    return trace_path, sidecar_path, meta


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for trace generation."""
    parser = argparse.ArgumentParser(
        description="Generate deterministic frozen JSONL benchmark traces and sidecar .meta.json."
    )
    parser.add_argument(
        "--workload",
        required=True,
        choices=["short", "mixed", "warmup", "sanity"],
        help="Workload preset to generate.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination JSONL path (sidecar .meta.json is written alongside it).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Local PRNG seed (default: 42).")
    parser.add_argument(
        "--arrival-rate-rps",
        type=float,
        default=2.0,
        help="Poisson arrival rate in requests/sec for short/mixed (default: 2.0).",
    )
    count_group = parser.add_mutually_exclusive_group()
    count_group.add_argument(
        "--num-requests",
        type=int,
        default=None,
        help="Exact number of requests to generate (mutually exclusive with --duration-s).",
    )
    count_group.add_argument(
        "--duration-s",
        type=float,
        default=None,
        help="Target Poisson trace duration in seconds (default 60.0 for short/mixed).",
    )
    parser.add_argument(
        "--long-ratio",
        type=float,
        default=0.25,
        help="Fraction of long requests in mixed/warmup workloads (default: 0.25).",
    )
    parser.add_argument(
        "--short-min-input",
        "--min-input",
        dest="short_min_input",
        type=int,
        default=64,
        help="Minimum input tokens for short requests (default: 64).",
    )
    parser.add_argument(
        "--short-max-input",
        "--max-input",
        dest="short_max_input",
        type=int,
        default=128,
        help="Maximum input tokens for short requests (default: 128).",
    )
    parser.add_argument(
        "--long-min-input",
        type=int,
        default=1024,
        help="Minimum input tokens for long requests (default: 1024).",
    )
    parser.add_argument(
        "--long-max-input",
        type=int,
        default=1536,
        help="Maximum input tokens for long requests (default: 1536).",
    )
    parser.add_argument(
        "--min-output",
        type=int,
        default=64,
        help="Minimum sampled max_tokens for short/mixed requests (default: 64).",
    )
    parser.add_argument(
        "--max-output",
        type=int,
        default=192,
        help="Maximum sampled max_tokens for short/mixed requests (default: 192).",
    )
    parser.add_argument(
        "--warmup-spacing-s",
        type=float,
        default=0.2,
        help="Inter-request spacing in seconds for warmup traces (default: 0.2).",
    )
    parser.add_argument(
        "--warmup-max-tokens",
        type=int,
        default=32,
        help="Output max_tokens for warmup requests (default: 32).",
    )
    parser.add_argument(
        "--sanity-spacing-s",
        type=float,
        default=0.1,
        help="Inter-request spacing in seconds for sanity traces (default: 0.1).",
    )
    parser.add_argument(
        "--sanity-max-tokens",
        type=int,
        default=64,
        help="Output max_tokens for sanity requests (default: 64).",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default=None,
        help="Optional HuggingFace tokenizer path/repo; enables exact chat-template sizing.",
    )
    parser.add_argument(
        "--max-seq-len-override",
        type=int,
        default=2048,
        help="Server max sequence length budget; enforces input+max_tokens <= N-32 (default: 2048).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for trace generation."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    is_poisson = args.workload in {"short", "mixed"}
    effective_duration = (
        60.0 if (is_poisson and args.num_requests is None and args.duration_s is None) else args.duration_s
    )

    requests, tokenizer_mode = generate_trace_requests(
        workload=args.workload,
        seed=args.seed,
        arrival_rate_rps=args.arrival_rate_rps,
        num_requests=args.num_requests,
        duration_s=effective_duration,
        long_ratio=args.long_ratio,
        short_input_range=(args.short_min_input, args.short_max_input),
        long_input_range=(args.long_min_input, args.long_max_input),
        output_range=(args.min_output, args.max_output),
        warmup_spacing_s=args.warmup_spacing_s,
        warmup_max_tokens=args.warmup_max_tokens,
        sanity_spacing_s=args.sanity_spacing_s,
        sanity_max_tokens=args.sanity_max_tokens,
        tokenizer_path=args.tokenizer_path,
        max_seq_len_override=args.max_seq_len_override,
    )

    trace_path, sidecar_path, meta = write_trace_bundle(
        args.output,
        requests,
        workload=args.workload,
        seed=args.seed,
        tokenizer_mode=tokenizer_mode,
        tokenizer_path=args.tokenizer_path,
        arrival_rate_rps=args.arrival_rate_rps if is_poisson else None,
        requested_num_requests=args.num_requests,
        requested_duration_s=effective_duration,
        max_seq_len_override=args.max_seq_len_override,
        extra_config={
            "short_input_range": [args.short_min_input, args.short_max_input],
            "long_input_range": [args.long_min_input, args.long_max_input],
            "output_range": [args.min_output, args.max_output],
            "long_ratio": args.long_ratio,
            "warmup_spacing_s": args.warmup_spacing_s,
            "warmup_max_tokens": args.warmup_max_tokens,
            "sanity_spacing_s": args.sanity_spacing_s,
            "sanity_max_tokens": args.sanity_max_tokens,
        },
    )
    print(
        f"Generated {meta['num_requests']} {args.workload} requests "
        f"({tokenizer_mode}) -> {trace_path} [sha256={meta['sha256'][:12]}..., meta={sidecar_path}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
