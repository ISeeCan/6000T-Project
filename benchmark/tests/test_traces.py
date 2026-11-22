"""Unit tests for benchmark schemas and deterministic trace generation."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from benchmark.generate_traces import (
    SANITY_PROMPTS,
    WORD_LIST,
    generate_trace_requests,
    main as generate_main,
    meta_path_for,
)
from benchmark.schemas import (
    ClientRequestResult,
    RunMetadata,
    ServerRequestSummary,
    ServerRunHeader,
    ServerSchedulerStep,
    TraceRequest,
    parse_server_metrics_jsonl,
    read_jsonl,
    sha256_file,
    write_jsonl,
)


class TestSchemas(unittest.TestCase):
    """Round-trip serialization, JSONL I/O, and server metrics parser tests."""

    def test_trace_request_roundtrip_and_validation(self) -> None:
        req = TraceRequest(
            req_id="mixed-00001",
            arrival_offset_s=0.425,
            prompt="a1b2c3d4e5f6-mixed-00001: amber beacon cedar",
            target_input_tokens=72,
            max_tokens=128,
            request_class="short",
            extra={"note": "pilot"},
        )
        restored = TraceRequest.from_dict(req.to_dict())
        self.assertEqual(restored, req)
        self.assertEqual(restored.arrival_pattern, "poisson")

        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "trace.jsonl"
            write_jsonl(path, [req])
            loaded = read_jsonl(path, TraceRequest)
            self.assertEqual(loaded, [req])

        invalid_cases = [
            {"req_id": "", "arrival_offset_s": 0.0, "prompt": "hi", "target_input_tokens": 10, "max_tokens": 10, "request_class": "short"},
            {"req_id": "r1", "arrival_offset_s": -0.1, "prompt": "hi", "target_input_tokens": 10, "max_tokens": 10, "request_class": "short"},
            {"req_id": "r1", "arrival_offset_s": 0.0, "prompt": "   ", "target_input_tokens": 10, "max_tokens": 10, "request_class": "short"},
            {"req_id": "r1", "arrival_offset_s": 0.0, "prompt": "hi", "target_input_tokens": 0, "max_tokens": 10, "request_class": "short"},
            {"req_id": "r1", "arrival_offset_s": 0.0, "prompt": "hi", "target_input_tokens": 10, "max_tokens": 0, "request_class": "short"},
            {"req_id": "r1", "arrival_offset_s": 0.0, "prompt": "hi", "target_input_tokens": True, "max_tokens": 10, "request_class": "short"},
            {"req_id": "r1", "arrival_offset_s": 0.0, "prompt": "hi", "target_input_tokens": 10, "max_tokens": 10, "request_class": "bursty"},
        ]
        for bad in invalid_cases:
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    TraceRequest.from_dict(bad)

    def test_client_request_result_roundtrip(self) -> None:
        ok_res = ClientRequestResult(
            req_id="mixed-00000",
            server_uid=12,
            request_class="long",
            scheduled_arrival_s=0.0,
            actual_send_s=0.0012,
            dispatch_jitter_ms=1.2,
            ttft_ms=85.4,
            completion_latency_ms=1120.5,
            target_input_tokens=1200,
            max_tokens=100,
            received_token_chunks=100,
            client_max_chunk_gap_ms=41.0,
            status="ok",
            http_status=200,
            finish_reason="length",
            error_msg=None,
        )
        err_res = ClientRequestResult(
            req_id="mixed-00001",
            server_uid=None,
            request_class="short",
            scheduled_arrival_s=0.5,
            actual_send_s=0.502,
            dispatch_jitter_ms=2.0,
            ttft_ms=None,
            completion_latency_ms=None,
            target_input_tokens=80,
            max_tokens=64,
            received_token_chunks=0,
            client_max_chunk_gap_ms=None,
            status="timeout",
            http_status=None,
            finish_reason=None,
            error_msg="Request timed out after 120s",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "client_results.jsonl"
            write_jsonl(path, [ok_res, err_res])
            loaded = read_jsonl(path, ClientRequestResult)
            self.assertEqual(loaded, [ok_res, err_res])

    def test_run_metadata_roundtrip_and_default_version(self) -> None:
        meta = RunMetadata(
            run_id="mixed__rps2.0__quota_k2__inst__rep1",
            git_commit="abc1234",
            minisgl_commit="9a91cfafe754aa85daee49998176275667eb58f2",
            hardware={"gpu": "RTX 5080", "vram_gb": 16},
            experiment={
                "workload": "mixed",
                "arrival_pattern": "poisson",
                "arrival_rate_rps": 2.0,
                "policy": "quota",
                "quota_k": 2,
                "policy_params": {"prefill_quota": 2},
                "instrumented": True,
                "repeat_id": 1,
            },
            sampling={"temperature": 0.0, "top_k": 1, "ignore_eos": True, "stream": True},
            server_config={"max_seq_len_override": 2048, "max_running_req": 32},
            trace={
                "path": "experiments/traces/mixed.jsonl",
                "sha256": "deadbeef",
                "num_requests": 120,
                "warmup_path": "experiments/traces/warmup.jsonl",
                "warmup_requests": 12,
                "tokenizer_mode": "hf_exact",
            },
            timing={"utc_start": "2026-11-22T12:00:00Z", "duration_s": 63.4},
        )
        self.assertEqual(meta.schema_version, 1)
        payload = meta.to_dict()
        self.assertEqual(RunMetadata.from_dict(payload), meta)

        without_version = dict(payload)
        del without_version["schema_version"]
        self.assertEqual(RunMetadata.from_dict(without_version), meta)

    def test_server_event_dataclasses_and_p0_only_parsing(self) -> None:
        header = ServerRunHeader(
            schema_version=1,
            model_path="Qwen/Qwen3-0.6B",
            schedule_policy="quota",
            prefill_quota=2,
            policy_params={"prefill_quota": 2},
            max_extend_tokens=512,
            max_running_req=32,
            max_seq_len_override=2048,
            num_page_override=16384,
            cache_type="radix",
            overlap_scheduling=True,
        )
        self.assertEqual(ServerRunHeader.from_dict(header.to_dict()), header)

        header_no_overrides = ServerRunHeader(
            model_path="Qwen/Qwen3-0.6B",
            schedule_policy="prefill_first",
            prefill_quota=None,
            policy_params={},
            max_extend_tokens=512,
            max_running_req=32,
            max_seq_len_override=None,
            num_page_override=None,
            cache_type="radix",
            overlap_scheduling=True,
        )
        self.assertIsNone(header_no_overrides.max_seq_len_override)
        self.assertIsNone(header_no_overrides.num_page_override)
        self.assertEqual(
            ServerRunHeader.from_dict(header_no_overrides.to_dict()),
            header_no_overrides,
        )
        omitted_overrides = header_no_overrides.to_dict()
        del omitted_overrides["max_seq_len_override"]
        del omitted_overrides["num_page_override"]
        self.assertEqual(ServerRunHeader.from_dict(omitted_overrides), header_no_overrides)

        with self.assertRaises(ValueError):
            ServerRunHeader(
                model_path="Qwen/Qwen3-0.6B",
                schedule_policy="prefill_first",
                prefill_quota=None,
                policy_params={},
                max_extend_tokens=512,
                max_running_req=32,
                max_seq_len_override=0,
                num_page_override=None,
                cache_type="radix",
                overlap_scheduling=True,
            )

        with self.assertRaises(ValueError):
            ServerRunHeader(
                model_path="Qwen/Qwen3-0.6B",
                schedule_policy="quota",
                prefill_quota=None,
                policy_params={},
                max_extend_tokens=512,
                max_running_req=32,
                max_seq_len_override=2048,
                num_page_override=16384,
                cache_type="radix",
                overlap_scheduling=True,
            )

        # P0-only JSON line (no P1 fields present)
        p0_only_dict = {
            "event": "request_summary",
            "uid": 7,
            "status": "finished",
            "input_tokens": 100,
            "output_tokens": 1,
            "max_token_gap_ms": None,
            "mean_token_gap_ms": None,
            "num_token_gaps": 0,
        }
        p0_summary = ServerRequestSummary.from_dict(p0_only_dict)
        self.assertIsNone(p0_summary.enqueue_ts_ns)
        self.assertIsNone(p0_summary.first_prefill_ts_ns)
        self.assertIsNone(p0_summary.first_token_ts_ns)
        self.assertIsNone(p0_summary.finish_ts_ns)
        self.assertIsNone(p0_summary.queue_wait_ms)
        self.assertIsNone(p0_summary.cached_tokens)

        for missing_p0_key in ("max_token_gap_ms", "mean_token_gap_ms"):
            incomplete = dict(p0_only_dict)
            del incomplete[missing_p0_key]
            with self.subTest(missing_p0_key=missing_p0_key):
                with self.assertRaises(ValueError):
                    ServerRequestSummary.from_dict(incomplete)

        p1_summary = ServerRequestSummary(
            uid=12,
            status="finished",
            input_tokens=512,
            output_tokens=128,
            max_token_gap_ms=42.315,
            mean_token_gap_ms=9.449,
            num_token_gaps=127,
            enqueue_ts_ns=12345678900000,
            first_prefill_ts_ns=12345688900000,
            first_token_ts_ns=12345708900000,
            finish_ts_ns=12346908900000,
            queue_wait_ms=10.0,
            cached_tokens=0,
        )
        self.assertEqual(ServerRequestSummary.from_dict(p1_summary.to_dict()), p1_summary)

        step = ServerSchedulerStep(
            step_idx=105,
            ts_ns=12345708900000,
            phase="prefill",
            batch_size=2,
            batch_tokens=1024,
            prefill_queue_len=5,
            decode_running_len=8,
            consec_prefill_count=2,
            fallback=False,
        )
        self.assertEqual(ServerSchedulerStep.from_dict(step.to_dict()), step)

        with tempfile.TemporaryDirectory() as tmpdir:
            metrics_path = Path(tmpdir) / "server_metrics.jsonl"
            write_jsonl(metrics_path, [header, p0_only_dict, p1_summary, step])
            parsed_header, parsed_summaries, parsed_steps = parse_server_metrics_jsonl(metrics_path)
            self.assertEqual(parsed_header, header)
            self.assertEqual(parsed_summaries, [p0_summary, p1_summary])
            self.assertEqual(parsed_steps, [step])

            bad_event_path = Path(tmpdir) / "bad_event.jsonl"
            write_jsonl(bad_event_path, [{"event": "unknown_event", "uid": 1}])
            with self.assertRaises(ValueError):
                parse_server_metrics_jsonl(bad_event_path)

            dup_header_path = Path(tmpdir) / "dup_header.jsonl"
            write_jsonl(dup_header_path, [header, header])
            with self.assertRaises(ValueError):
                parse_server_metrics_jsonl(dup_header_path)


class TestGenerateTraces(unittest.TestCase):
    """Determinism, arrival ordering, prefix uniqueness, workload rules, and safety bounds."""

    def test_embedded_word_list_integrity(self) -> None:
        self.assertEqual(len(WORD_LIST), len(set(WORD_LIST)))
        for word in WORD_LIST:
            self.assertTrue(word.isalpha() and word.islower() and 3 <= len(word) <= 6, word)

    def test_determinism_and_no_global_rng_mutation(self) -> None:
        random.seed(12345)
        expected_next_global = random.Random(12345).random()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            out1 = tmp / "mixed_a.jsonl"
            out2 = tmp / "mixed_b.jsonl"
            out3 = tmp / "mixed_diff_seed.jsonl"

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(
                    generate_main(
                        [
                            "--workload", "mixed",
                            "--output", str(out1),
                            "--seed", "42",
                            "--arrival-rate-rps", "2.0",
                            "--duration-s", "30.0",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    generate_main(
                        [
                            "--workload", "mixed",
                            "--output", str(out2),
                            "--seed", "42",
                            "--arrival-rate-rps", "2.0",
                            "--duration-s", "30.0",
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    generate_main(
                        [
                            "--workload", "mixed",
                            "--output", str(out3),
                            "--seed", "99",
                            "--arrival-rate-rps", "2.0",
                            "--duration-s", "30.0",
                        ]
                    ),
                    0,
                )

            self.assertEqual(random.random(), expected_next_global)
            sha1 = sha256_file(out1)
            sha2 = sha256_file(out2)
            sha3 = sha256_file(out3)
            self.assertEqual(sha1, sha2)
            self.assertEqual(out1.read_bytes(), out2.read_bytes())
            self.assertNotEqual(sha1, sha3)

            meta1 = json.loads(meta_path_for(out1).read_text(encoding="utf-8"))
            self.assertEqual(meta1["seed"], 42)
            self.assertEqual(meta1["tokenizer_mode"], "approx")
            self.assertEqual(meta1["workload"], "mixed")
            self.assertEqual(meta1["arrival_rate_rps"], 2.0)
            self.assertEqual(meta1["max_seq_len_override"], 2048)
            self.assertEqual(meta1["sha256"], sha1)
            self.assertIn("input_tokens", meta1["length_stats"])
            self.assertIn("max_tokens", meta1["length_stats"])
            self.assertEqual(meta1["num_requests"], len(read_jsonl(out1, TraceRequest)))

    def test_monotonic_arrivals_starting_at_zero(self) -> None:
        cases = [
            {"workload": "short", "num_requests": 40, "arrival_rate_rps": 3.5},
            {"workload": "mixed", "duration_s": 25.0, "arrival_rate_rps": 2.0},
            {"workload": "warmup"},
            {"workload": "sanity"},
        ]
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                reqs, mode = generate_trace_requests(**kwargs)
                self.assertEqual(mode, "approx")
                self.assertGreater(len(reqs), 0)
                self.assertEqual(reqs[0].arrival_offset_s, 0.0)
                for prev, curr in zip(reqs, reqs[1:]):
                    self.assertLessEqual(prev.arrival_offset_s, curr.arrival_offset_s)

    def test_anti_radix_cache_prefix_uniqueness(self) -> None:
        short_reqs, _ = generate_trace_requests(workload="short", seed=42, num_requests=80)
        mixed_reqs, _ = generate_trace_requests(workload="mixed", seed=42, num_requests=80)
        warmup_reqs, _ = generate_trace_requests(workload="warmup", seed=42)

        for label, group in [("short", short_reqs), ("mixed", mixed_reqs), ("warmup", warmup_reqs)]:
            prefixes_32 = [r.prompt[:32] for r in group]
            self.assertEqual(len(prefixes_32), len(set(prefixes_32)), f"Duplicate prefix in {label}")

        warmup_prefixes = {r.prompt[:32] for r in warmup_reqs}
        short_prefixes = {r.prompt[:32] for r in short_reqs}
        mixed_prefixes = {r.prompt[:32] for r in mixed_reqs}
        self.assertTrue(warmup_prefixes.isdisjoint(short_prefixes))
        self.assertTrue(warmup_prefixes.isdisjoint(mixed_prefixes))
        self.assertTrue(short_prefixes.isdisjoint(mixed_prefixes))

    def test_mixed_workload_proportions_and_bounds(self) -> None:
        reqs, _ = generate_trace_requests(
            workload="mixed",
            seed=7,
            num_requests=80,
            long_ratio=0.25,
            short_input_range=(64, 128),
            long_input_range=(1024, 1536),
            output_range=(64, 192),
        )
        short_reqs = [r for r in reqs if r.request_class == "short"]
        long_reqs = [r for r in reqs if r.request_class == "long"]
        self.assertEqual(len(short_reqs), 60)
        self.assertEqual(len(long_reqs), 20)

        for r in short_reqs:
            self.assertGreaterEqual(r.target_input_tokens, 64)
            self.assertLessEqual(r.target_input_tokens, 128)
            self.assertGreaterEqual(r.max_tokens, 64)
            self.assertLessEqual(r.max_tokens, 192)
        for r in long_reqs:
            self.assertGreaterEqual(r.target_input_tokens, 1024)
            self.assertLessEqual(r.target_input_tokens, 1536)
            self.assertGreaterEqual(r.max_tokens, 64)
            self.assertLessEqual(r.max_tokens, 192)

        all_short, _ = generate_trace_requests(workload="mixed", seed=7, num_requests=20, long_ratio=0.0)
        self.assertTrue(all(r.request_class == "short" for r in all_short))
        all_long, _ = generate_trace_requests(workload="mixed", seed=7, num_requests=20, long_ratio=1.0)
        self.assertTrue(all(r.request_class == "long" for r in all_long))

    def test_sequence_length_safety_invariant_and_failures(self) -> None:
        reqs, _ = generate_trace_requests(
            workload="mixed",
            seed=11,
            num_requests=60,
            max_seq_len_override=2048,
        )
        for r in reqs:
            self.assertLessEqual(r.target_input_tokens + r.max_tokens, 2048 - 32)

        with self.assertRaises(ValueError):
            generate_trace_requests(
                workload="short",
                short_input_range=(64, 2000),
                output_range=(64, 200),
                max_seq_len_override=2048,
            )

        with self.assertRaises(ValueError):
            generate_trace_requests(
                workload="mixed",
                long_input_range=(1024, 2000),
                output_range=(64, 200),
                max_seq_len_override=2048,
            )

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_out = Path(tmpdir) / "bad.jsonl"
            with self.assertRaises(ValueError):
                generate_main(
                    [
                        "--workload", "short",
                        "--output", str(bad_out),
                        "--max-input", "2000",
                        "--max-output", "200",
                        "--max-seq-len-override", "2048",
                    ]
                )

    def test_sanity_and_warmup_presets(self) -> None:
        sanity_reqs, _ = generate_trace_requests(workload="sanity")
        self.assertEqual(len(sanity_reqs), 10)
        self.assertEqual([r.prompt for r in sanity_reqs], list(SANITY_PROMPTS))
        self.assertEqual(len({r.prompt for r in sanity_reqs}), 10)
        self.assertEqual(len({r.prompt[:24] for r in sanity_reqs}), 10)
        for idx, r in enumerate(sanity_reqs):
            self.assertEqual(r.request_class, "sanity")
            self.assertEqual(r.max_tokens, 64)
            self.assertEqual(r.arrival_offset_s, round(idx * 0.1, 6))

        warmup_reqs, _ = generate_trace_requests(workload="warmup", seed=42)
        self.assertEqual(len(warmup_reqs), 12)
        for idx, r in enumerate(warmup_reqs):
            self.assertEqual(r.request_class, "warmup")
            self.assertEqual(r.max_tokens, 32)
            self.assertEqual(r.arrival_offset_s, round(idx * 0.2, 6))
        buckets = {r.extra["length_bucket"] for r in warmup_reqs}
        self.assertEqual(buckets, {"short", "long"})

    def test_cli_mutually_exclusive_count_flags_and_direct_script_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out = Path(tmpdir) / "cli.jsonl"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(_REPO_ROOT) / "benchmark" / "generate_traces.py"),
                    "--workload", "short",
                    "--output", str(out),
                    "--num-requests", "5",
                    "--duration-s", "10",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)

    def test_lazy_hf_tokenizer_mode_with_mock(self) -> None:
        class _FakeTokenizer:
            def __init__(self) -> None:
                self.chat_calls: list[tuple[list[dict[str, str]], bool, bool]] = []

            def apply_chat_template(
                self,
                messages: list[dict[str, str]],
                tokenize: bool = False,
                add_generation_prompt: bool = True,
            ) -> str:
                self.chat_calls.append((messages, tokenize, add_generation_prompt))
                return (
                    f"<|im_start|>user\n{messages[0]['content']}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )

            def encode(self, text: str) -> list[int]:
                # Deterministic mock: 6 template tokens + split content tokens
                tokens = text.replace("-", " ").replace(":", " ").replace("\n", " ").split()
                return list(range(6 + len(tokens)))

        fake_tok = _FakeTokenizer()
        fake_auto = mock.Mock()
        fake_auto.from_pretrained.return_value = fake_tok
        fake_transformers = types.ModuleType("transformers")
        fake_transformers.AutoTokenizer = fake_auto  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"transformers": fake_transformers}):
            reqs, mode = generate_trace_requests(
                workload="short",
                seed=5,
                num_requests=6,
                short_input_range=(64, 96),
                tokenizer_path="Qwen/Qwen3-0.6B",
            )

        self.assertEqual(mode, "hf_exact")
        fake_auto.from_pretrained.assert_called_once_with("Qwen/Qwen3-0.6B")
        self.assertGreater(len(fake_tok.chat_calls), 0)
        self.assertTrue(
            all(tok is False and add_gen is True for _, tok, add_gen in fake_tok.chat_calls)
        )
        for r in reqs:
            templated = fake_tok.apply_chat_template(
                [{"role": "user", "content": r.prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            expected_len = len(fake_tok.encode(templated))
            self.assertEqual(r.target_input_tokens, expected_len)
            self.assertGreaterEqual(r.target_input_tokens, 64)
            self.assertLessEqual(r.target_input_tokens, 96)


if __name__ == "__main__":
    unittest.main()
