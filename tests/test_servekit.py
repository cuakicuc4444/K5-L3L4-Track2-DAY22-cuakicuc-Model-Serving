"""Tests that need no model and no llama.cpp: arithmetic, parsing, the streaming client against a fake server."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from servekit import kv, load, prompts  # noqa: E402
from servekit.client import complete  # noqa: E402

CFG = ROOT / "data" / "configs"


# ---------------------------------------------------------------- KV arithmetic
@pytest.mark.parametrize("name,bpt", [("Qwen3-0.6B", 114688), ("Qwen3-1.7B", 114688), ("Qwen3-4B", 147456),
                                      ("Qwen3-8B", 147456), ("Qwen3-14B", 163840)])
def test_kv_bytes_per_token_qwen3(name, bpt):
    assert kv.kv_bytes_per_token(kv.load_config(CFG / f"{name}.json")) == bpt


def test_kv_mib_matches_llama_server_measurement():
    # measured on llama.cpp b12977, Apple M4, Qwen3-0.6B, -c 4096: f16 448.00, q8_0 238.00, q4_0 126.00 MiB
    cfg = kv.load_config(CFG / "Qwen3-0.6B.json")
    assert kv.kv_mib(cfg, 4096, "f16") == pytest.approx(448.0)
    assert kv.kv_mib(cfg, 4096, "q8_0") == pytest.approx(238.0)
    assert kv.kv_mib(cfg, 4096, "q4_0") == pytest.approx(126.0)


@pytest.mark.parametrize("cfg,needle", [
    ({"num_hidden_layers": 61, "num_attention_heads": 128, "kv_lora_rank": 512, "hidden_size": 7168}, "MLA"),
    ({"num_hidden_layers": 40, "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 256, "hidden_size": 2048,
      "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 10}, "hybrid"),
])
def test_kv_refuses_models_the_formula_does_not_fit(cfg, needle):
    with pytest.raises(ValueError, match=needle):
        kv.kv_bytes_per_token(cfg)


def test_head_dim_falls_back_to_hidden_over_heads():
    cfg = {"num_hidden_layers": 32, "num_attention_heads": 32, "num_key_value_heads": 8, "hidden_size": 4096}  # Llama-3-8B
    assert kv.kv_bytes_per_token(cfg) == 2 * 32 * 8 * 128 * 2


LOG = """\
0.00.127.475 I llama_kv_cache:       MTL0 KV buffer size =     0.00 MiB
0.00.127.476 I llama_kv_cache: size =  448.00 MiB (  4096 cells,  28 layers,  1/1 seqs), K (f16):  224.00 MiB, V (f16):  224.00 MiB
0.00.215.000 I llama_kv_cache:       MTL0 KV buffer size =   448.00 MiB
0.00.215.001 I llama_kv_cache: size =  448.00 MiB (  4096 cells,  28 layers,  1/1 seqs), K (f16):  224.00 MiB, V (f16):  224.00 MiB
"""


def test_parse_server_log_takes_the_real_allocation_not_the_fit_pass():
    r = kv.parse_server_log(LOG)
    assert r["total_mib"] == 448.0 and r["cells"] == 4096 and r["layers"] == 28 and r["k_type"] == "f16"
    assert r["buffers_mib"] == {"MTL0": 448.0}


def test_parse_server_log_empty():
    assert kv.parse_server_log("nothing here") == {}


def test_parse_server_log_skips_zero_fit_pass():
    text = """\
llama_kv_cache: size = 0.00 MiB (0 cells, 28 layers, 1/1 seqs), K (f16): 0.00 MiB, V (f16): 0.00 MiB
llama_kv_cache: size = 448.00 MiB (4096 cells, 28 layers, 1/1 seqs), K (f16): 224.00 MiB, V (f16): 224.00 MiB
"""
    assert kv.parse_server_log(text)["total_mib"] == 448.0


@pytest.mark.skipif(os.name != "nt", reason="Windows executables use the .exe suffix")
def test_find_llama_binary_in_directory_with_implicit_exe_suffix(tmp_path, monkeypatch):
    from servekit import server

    executable = tmp_path / "llama-server.exe"
    executable.touch()
    monkeypatch.setenv("LLAMA_BIN_DIR", str(tmp_path))

    assert server.find("llama-server") == str(executable)


@pytest.mark.skipif(os.name != "nt", reason="Windows subprocesses use terminate()")
def test_stop_process_uses_terminate_on_windows():
    from servekit.server import _stop_process

    class Process:
        terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            return 0

    proc = Process()
    _stop_process(proc)

    assert proc.terminated


def test_kv_unknown_cache_type_has_a_clear_error():
    cfg = kv.load_config(CFG / "Qwen3-0.6B.json")
    with pytest.raises(ValueError, match="unknown KV cache type"):
        kv.kv_bytes_per_token(cfg, "bogus")


# ---------------------------------------------------------------- load generator maths
def test_arrivals_poisson_mean_and_determinism():
    a = load.arrivals(2.0, 4000, seed=1)
    assert a == load.arrivals(2.0, 4000, seed=1)
    assert a[-1] == pytest.approx(4000 / 2.0)  # rescaled: exactly n / rate
    short = load.arrivals(3.0, 20, seed=22)
    assert short[-1] == pytest.approx(20 / 3.0)  # a 20-request run offers exactly the rate asked for
    assert all(x < y for x, y in zip(a, a[1:]))


def test_arrivals_burstiness_changes_spread_not_mean():
    gaps = lambda xs: [y - x for x, y in zip([0] + xs, xs)]  # noqa: E731
    calm, bursty = gaps(load.arrivals(1.0, 4000, 3, 4.0)), gaps(load.arrivals(1.0, 4000, 3, 0.25))
    var = lambda g: sum((x - sum(g) / len(g)) ** 2 for x in g) / len(g)  # noqa: E731
    assert sum(calm) / len(calm) == pytest.approx(1.0, rel=0.08) and sum(bursty) / len(bursty) == pytest.approx(1.0, rel=0.15)
    assert var(bursty) > 4 * var(calm)


def test_percentile_nearest_rank():
    xs = list(range(1, 21))  # 1..20
    assert load.pct(xs, 95) == 19 and load.pct(xs, 50) == 10 and load.pct(xs, 100) == 20
    assert load.pct([], 95) is None and load.pct([None, 3.0], 50) == 3.0


def test_knee_stops_at_first_miss():
    pts = [{"rate": 0.1, "ttft_p95_s": 0.4}, {"rate": 0.2, "ttft_p95_s": 1.1}, {"rate": 0.4, "ttft_p95_s": 2.6},
           {"rate": 0.8, "ttft_p95_s": 1.9}]  # a lucky point after the miss must not count
    assert load.knee(pts, 2.0) == 0.2
    assert load.knee(pts, 0.3) is None
    assert load.knee([{"rate": 0.1, "ttft_p95_s": 0.4, "n_err": 2}], 2.0) is None
    # an overloaded level whose short run still shows a low p95 is not the knee
    assert load.knee([{"rate": 1, "ttft_p95_s": 0.5, "stable": True}, {"rate": 2, "ttft_p95_s": 1.5, "stable": False}], 2.0) == 1


def test_summarize_flags_a_growing_queue():
    from servekit.client import Result
    steady = [Result(ok=True, ttft=0.1, e2e=0.4, n_out=4) for _ in range(20)]
    assert load.summarize(steady, wall_s=10.4, slo_ttft=2, slo_itl=0.1, offered_rps=2.0)["stable"] is True
    # 20 requests offered at 4/s (5 s) but the server needed 9 s: it served ~2.2/s, the queue grew
    assert load.summarize(steady, wall_s=9.0, slo_ttft=2, slo_itl=0.1, offered_rps=4.0)["stable"] is False


def test_summarize_goodput_counts_only_requests_inside_both_slos():
    from servekit.client import Result
    rs = [Result(ok=True, ttft=0.5, itl=[0.05] * 3, n_out=4), Result(ok=True, ttft=2.5, itl=[0.05], n_out=2),
          Result(ok=True, ttft=0.4, itl=[0.3, 0.3], n_out=3), Result(ok=False, error="timeout")]
    s = load.summarize(rs, wall_s=10.0, slo_ttft=2.0, slo_itl=0.1)
    assert s["n_ok"] == 3 and s["n_err"] == 1
    assert s["goodput_rps"] == pytest.approx(0.1) and s["achieved_rps"] == pytest.approx(0.3)
    assert s["throughput_tok_s"] == pytest.approx(0.9)


# ---------------------------------------------------------------- streaming client vs a fake llama-server
async def _fake_server(events: list[tuple[float, dict]], split_at: int = 7, status: int = 200):
    """Chunked SSE; every event is cut into two HTTP chunks to catch clients that assume line == chunk."""
    async def handle(reader, writer):
        while (await reader.readline()) not in (b"\r\n", b""):
            pass
        await reader.read(100)  # body (small)
        writer.write(f"HTTP/1.1 {status} OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n".encode())
        for delay, ev in events:
            await asyncio.sleep(delay)
            raw = f"data: {json.dumps(ev)}\n\n".encode()
            for part in (raw[:split_at], raw[split_at:]):
                writer.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
            await writer.drain()
        writer.write(b"0\r\n\r\n")
        await writer.drain()
        writer.close()
    return await asyncio.start_server(handle, "127.0.0.1", 0)


def test_client_times_first_token_and_rhythm_and_keeps_timings():
    events = [(0.15, {"content": "Đơn", "tokens": [1], "stop": False}), (0.05, {"content": " LX", "tokens": [2], "stop": False}),
              (0.05, {"content": "1", "tokens": [3], "stop": False}),
              (0.0, {"content": "", "stop": True, "timings": {"prompt_n": 42, "cache_n": 2990}, "tokens_cached": 3036})]

    async def go():
        srv = await _fake_server(events)
        port = srv.sockets[0].getsockname()[1]
        async with srv:
            return await complete(f"http://127.0.0.1:{port}", {"prompt": "x", "n_predict": 3})
    r = asyncio.run(go())
    assert r.ok, r.error
    assert r.text == "Đơn LX1" and r.n_out == 3
    assert 0.12 < r.ttft < 0.5 and len(r.itl) == 2 and all(0.03 < x < 0.3 for x in r.itl)
    assert r.timings == {"prompt_n": 42, "cache_n": 2990} and r.row()["cache_n"] == 2990


def test_client_reports_http_errors():
    async def go():
        srv = await _fake_server([(0, {"error": {"code": 400, "message": "context too long"}})], status=400)
        port = srv.sockets[0].getsockname()[1]
        async with srv:
            return await complete(f"http://127.0.0.1:{port}", {"prompt": "x"})
    r = asyncio.run(go())
    assert not r.ok and "context too long" in r.error


def test_client_connection_refused_is_an_error_not_a_crash():
    r = asyncio.run(complete("http://127.0.0.1:9", {"prompt": "x"}, timeout=3))
    assert not r.ok and r.error


# ---------------------------------------------------------------- prompts and the Vietnamese gate
def test_layouts_share_tokens_but_not_the_prefix():
    a, b = prompts.turn_prompt("A", 3, "Q?"), prompts.turn_prompt("B", 3, "Q?")
    assert sorted(a) == sorted(b) or abs(len(a) - len(b)) < 4  # same content, rearranged
    blk = prompts.agent_block()
    assert a.startswith("<|im_start|>system\n" + blk[:200])
    assert not b.startswith("<|im_start|>system\n" + blk[:50]) and prompts.clock(3) in b.split("\n")[1]
    assert prompts.turn_prompt("A", 4, "Q?")[:3000] == a[:3000]  # A: the first 3000 chars never change between turns


@pytest.mark.parametrize("kind,answer,output,ok", [
    ("weight_sum", "910", "364 + 368 + 178 = 910 kg.", True),
    ("weight_sum", "1846", "Tổng là 1.846 kg", True),
    ("plate", "51C-205.66", "Biển số: 51C-205.66", True),
    ("plate", "51C-205.66", "51C-205.67", False),
    ("time_add", "16:45", "15:15 + 90 phút = 21:05", False),
    ("time_add", "14:45", "14h45", True),
    ("cod_rule", "không", "Không.", True),
    ("overload", "có", "Không, vì vượt 95 %", False),
    ("phone3", "083", "Ba số cuối điện thoại của khách là 908.", False),
    ("phone3", "969", "3 chữ số cuối: 969", True),
    ("status", "giao thất bại", "giao thất bại", True),
    ("status", "đã giao", "đang giao hoặc đã giao", False),
    ("depot_city", "Cần Thơ", "Cần Thơ", True),
    ("depot_city", "Đà Nẵng", "Kho DN1 ở tỉnh HCM.", False),
])
def test_gate_extracts_the_concluded_value(kind, answer, output, ok):
    assert prompts.gate_correct({"kind": kind, "answer": answer, "accept": [answer]}, output) is ok


def test_vi_tasks_have_unique_ids_and_answerable_notes():
    tasks = prompts.load_jsonl("vi_tasks.jsonl")
    assert len(tasks) == 30 and len({t["id"] for t in tasks}) == 30
    for t in tasks:
        assert t["answer"] in t["accept"]
        if t["kind"] in ("plate", "status", "phone3"):
            assert t["answer"] in t["note"]  # the key is in the note, not in the model's memory
        if t["kind"] == "depot_city":
            assert t["answer"] in t["note"]
