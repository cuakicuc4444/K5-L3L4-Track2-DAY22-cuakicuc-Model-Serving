#!/usr/bin/env python3
"""Task 2 · Prompt order (25′): does putting the clock at the top cost the prefix cache?

Three runs of the same 20 agent turns (~3k-token system + 18 tools, a new question each turn), one slot:

  A    stable block first, time + question last          --cache-reuse 0
  B    time first, then the block                        --cache-reuse 0     (llama.cpp default)
  B'   time first, then the block                        --cache-reuse 256   (reuse chunks by KV shifting)

  python steps/2_prompt_order.py --model models/Qwen3-8B-Q4_K_M.gguf
  python steps/2_prompt_order.py --model ... --turns 20 --variants A:0 B:0 B:256

Optional --trim-demo: what --cache-reuse is actually for. The old prompt starts with a handover note; the new one is
the same prompt with that note removed (a trimmed history). Run with reuse 0 and 256 and compare.

Per turn we keep TTFT (client clock) and llama-server's own prompt_n / cache_n: how many prompt tokens
were computed vs taken from the cache. Do not predict the result in the report before you measure it.
Output: results/prompt_order.json, results/prompt_order.svg
"""
from __future__ import annotations

import argparse
import json
import statistics

from _common import ROOT, find_model, save, stamp, table

from servekit import svgplot
from servekit.client import complete_sync
from servekit.prompts import NO_THINK, agent_block, load_jsonl, turn_prompt
from servekit.server import llama_server, version


def run_variant(model: str, layout: str, reuse: int, turns: int, port: int, n_predict: int) -> dict:
    qs = load_jsonl("questions.jsonl")
    log = ROOT / "results" / "logs" / f"prompt-{layout}-reuse{reuse}.log"
    rows = []
    with llama_server(model, port, 8192, 1, ["--cache-reuse", str(reuse)], log=log) as (url, argv):
        # warm-up turn (-1): fills the cache and pays one-time costs (Metal/CUDA graph build). Not counted.
        for t in range(-1, turns):
            q = qs[(t + 1) % len(qs)]["text"]
            r = complete_sync(url, {"prompt": turn_prompt(layout, t + 1, q), "n_predict": n_predict,
                                    "temperature": 0, "cache_prompt": True, "id_slot": 0})
            if not r.ok:
                raise SystemExit(f"{layout}/reuse {reuse}, lượt {t}: {r.error}")
            if t >= 0:
                rows.append({"turn": t, **r.row()})
                print(f"  lượt {t + 1}/{turns}: TTFT {r.ttft:.1f}s · cache_n {r.timings.get('cache_n')}",
                      flush=True)
            if t == 0:  # time check after the first counted turn: warn instead of silently overrunning the 25′ box
                left = r.e2e * (turns - 1) / 60
                if left > 12:
                    print(f"  ⚠ lượt này mất {r.e2e:.0f}s → còn ~{left:.0f} phút cho {layout}·reuse {reuse}. "
                          f"Hết giờ thì Ctrl+C, chạy lại với --turns 10 (ghi rõ trong REPORT) hoặc dùng model nhỏ hơn.")
    ttft = [x["ttft_s"] for x in rows]
    return {"variant": f"{layout}·reuse {reuse}", "layout": layout, "cache_reuse": reuse, "argv": [argv[0].split("/")[-1]] + argv[1:],
            "turns": rows, "ttft_median_s": statistics.median(ttft), "ttft_mean_s": statistics.fmean(ttft),
            "prompt_n_median": statistics.median(x["prompt_n"] or 0 for x in rows),
            "cache_n_median": statistics.median(x["cache_n"] or 0 for x in rows)}


def trim_demo(model: str, port: int) -> list[dict]:
    blk = agent_block()
    wrap = lambda head: (f"<|im_start|>system\n{head}{blk}<|im_end|>\n<|im_start|>user\nĐơn LX12345678 đang ở đâu?<|im_end|>\n"  # noqa: E731
                         f"<|im_start|>assistant\n{NO_THINK}")
    old = wrap("Ghi chú ca trước: xe 29H-123.45 đã về kho HN1 lúc 07:58, đơn LX11112222 bàn giao cho ca sáng.\n\n")
    new = wrap("")
    out = []
    for reuse in (0, 256):
        log = ROOT / "results" / "logs" / f"trim-reuse{reuse}.log"
        with llama_server(model, port, 8192, 1, ["--cache-reuse", str(reuse)], log=log) as (url, _):
            for name, p in (("old: có ghi chú ở đầu", old), ("new: bỏ ghi chú", new)):
                r = complete_sync(url, {"prompt": p, "n_predict": 4, "temperature": 0, "cache_prompt": True, "id_slot": 0})
                out.append({"cache_reuse": reuse, "request": name, **r.row()})
    print(table([[x["cache_reuse"], x["request"], f"{x['ttft_s'] * 1000:.0f}", x["prompt_n"], x["cache_n"]] for x in out],
                ["reuse", "request", "TTFT ms", "prompt_n", "cache_n"]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model")
    ap.add_argument("--turns", type=int, default=20)
    ap.add_argument("--variants", nargs="*", default=["A:0", "B:0", "B:256"], help="layout:cache-reuse")
    ap.add_argument("--n-predict", type=int, default=8, help="chỉ cần vài token: thí nghiệm đo chữ đầu")
    ap.add_argument("--port", type=int, default=8792)
    ap.add_argument("--trim-demo", action="store_true", help="thêm thí nghiệm nhỏ: bỏ một đoạn đầu thay vì đổi một token")
    a = ap.parse_args()
    model = find_model(a.model, "*Q4_K_M*.gguf")
    trim = trim_demo(model, a.port) if a.trim_demo else None

    progress_path = ROOT / "results" / "prompt_order.json"
    runs = []
    if progress_path.exists():
        try:
            previous = json.loads(progress_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise SystemExit(f"{progress_path} không phải JSON hợp lệ: {e}") from e
        if (previous.get("status") == "in_progress"
                and previous.get("model") == model.split("/")[-1]
                and previous.get("turns_requested") == a.turns
                and previous.get("n_predict") == a.n_predict
                and previous.get("variants_requested") == a.variants):
            runs = previous.get("runs", [])
            if runs:
                print(f"Tiếp tục: giữ lại {len(runs)} biến thể đã hoàn tất.")

    for v in a.variants:
        layout, reuse = v.split(":")
        variant = f"{layout}·reuse {reuse}"
        if any(r.get("variant") == variant and len(r.get("turns", [])) >= a.turns for r in runs):
            print(f"✓ {variant}: đã hoàn tất, bỏ qua")
            continue
        print(f"… {layout} với --cache-reuse {reuse}: {a.turns} lượt")
        runs.append(run_variant(model, layout, int(reuse), a.turns, a.port, a.n_predict))
        save("prompt_order.json", stamp(
            f"llama.cpp {version()}", model=model.split("/")[-1], n_predict=a.n_predict, runs=runs,
            trim_demo=trim, status="in_progress", turns_requested=a.turns, variants_requested=a.variants,
        ))
    print(table([[r["variant"], f"{r['ttft_median_s'] * 1000:.0f}", int(r["prompt_n_median"]), int(r["cache_n_median"])] for r in runs],
                ["biến thể", "TTFT trung vị (ms)", "prompt_n trung vị", "cache_n trung vị"]))
    svgplot.lines(
        ROOT / "results" / "prompt_order.svg",
        [{"name": r["variant"], "pts": [(x["turn"] + 1, x["ttft_s"] * 1000) for x in r["turns"]]} for r in runs],
        title="TTFT theo lượt: cùng token, khác thứ tự", xlabel="lượt", ylabel="TTFT (ms)")
    save("prompt_order.json", stamp(
        f"llama.cpp {version()}", model=model.split("/")[-1], n_predict=a.n_predict, runs=runs,
        trim_demo=trim, status="complete", turns_requested=a.turns, variants_requested=a.variants,
    ))


if __name__ == "__main__":
    main()
