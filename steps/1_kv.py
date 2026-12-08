#!/usr/bin/env python3
"""Task 1 · KV calculator (20′): bytes/token from config.json, then check it against what llama-server allocates.

  python steps/1_kv.py                                   # calculator only: every config in data/configs/
  python steps/1_kv.py --model models/Qwen3-8B-Q4_K_M.gguf --config data/configs/Qwen3-8B.json
  python steps/1_kv.py --model ... --config ... --cache-types f16 q8_0     # also try a quantized KV cache

Output: results/kv.json (calculated table + one or more server checks).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from _common import ROOT, find_model, save, stamp, table

from servekit import kv
from servekit.server import llama_server, version


def calc_rows(configs: list[Path], ctx: int) -> list[dict]:
    rows = []
    for c in configs:
        cfg = kv.load_config(c)
        try:
            s = kv.attention_shape(cfg)
            bpt = kv.kv_bytes_per_token(cfg)
            rows.append({"config": c.name, **s, "bytes_per_token_f16": bpt, "kib_per_token_f16": bpt / 1024,
                         "mib_at_ctx_f16": kv.kv_mib(cfg, ctx), "mib_at_32k_f16": kv.kv_mib(cfg, 32768)})
        except ValueError as e:
            rows.append({"config": c.name, "skipped": str(e)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="*", default=sorted((ROOT / "data" / "configs").glob("*.json")), type=Path)
    ap.add_argument("--ctx", type=int, default=4096, help="-c cho llama-server (mặc định 4096)")
    ap.add_argument("--model", help="file GGUF để kiểm với server; bỏ trống = chỉ tính")
    ap.add_argument("--config", type=Path, help="config.json đúng với --model")
    ap.add_argument("--cache-types", nargs="*", default=["f16"], help="kiểu KV: f16, q8_0, q4_0 …")
    ap.add_argument("--port", type=int, default=8792)
    a = ap.parse_args()

    unknown_types = [ct.lower() for ct in a.cache_types if ct.lower() not in kv.CACHE_TYPE_BYTES]
    if unknown_types:
        raise SystemExit(
            f"Không hỗ trợ kiểu KV: {', '.join(sorted(set(unknown_types)))}. "
            f"Chọn trong: {', '.join(sorted(kv.CACHE_TYPE_BYTES))}"
        )
    if a.ctx <= 0:
        raise SystemExit("--ctx phải là số nguyên dương")
    a.cache_types = [ct.lower() for ct in a.cache_types]

    rows = calc_rows(a.configs, a.ctx)
    print(table([[r["config"], r.get("layers"), r.get("kv_heads"), r.get("head_dim"),
                  r.get("bytes_per_token_f16") and int(r["bytes_per_token_f16"]),
                  r.get("mib_at_ctx_f16") and f"{r['mib_at_ctx_f16']:.1f}", r.get("skipped", "")] for r in rows],
                ["config", "layers", "kv_heads", "head_dim", "B/token", f"MiB@{a.ctx}", "note"]))

    checks = []
    if a.model:
        model = find_model(a.model, "*.gguf")
        if not a.config:
            raise SystemExit("--model cần kèm --config (config.json của đúng model đó).")
        cfg = kv.load_config(a.config)
        for ct in a.cache_types:
            extra = ["-ctk", ct, "-ctv", ct] + (["-fa", "on"] if ct != "f16" else [])
            log = ROOT / "results" / "logs" / f"kv-{Path(model).stem}-{ct}.log"
            # -v: in llama.cpp b12977 the KV size line is only printed at verbose level
            with llama_server(model, a.port, a.ctx, 1, extra, log=log, verbose=True) as (_, argv):
                pass
            rep = kv.parse_server_log(log.read_text(encoding="utf-8", errors="replace"))
            calc = kv.kv_mib(cfg, rep.get("cells", a.ctx), ct)
            got = rep.get("total_mib")
            diff = None if got is None else (got - calc) / calc * 100
            checks.append({"model": Path(model).name, "config": a.config.name, "cache_type": ct, "ctx": a.ctx,
                           "cells": rep.get("cells"), "calc_mib": round(calc, 2), "server_mib": got,
                           "diff_pct": None if diff is None else round(diff, 2), "server_log": str(log.relative_to(ROOT)),
                           "argv": [Path(argv[0]).name] + argv[1:]})
            print(f"{ct:>5}: tính {calc:8.2f} MiB · server {got if got is not None else '?':>8} MiB · lệch "
                  f"{'?' if diff is None else f'{diff:+.2f} %'}")
            if got is None:
                print(f"   Không tìm thấy dòng KV trong {log}. Mở log, tìm 'KV' hoặc 'llama_kv_cache', ghi số vào REPORT.")
    save("kv.json", stamp(f"llama.cpp {version()}" if a.model else "calculator only", ctx=a.ctx, calc=rows, server_checks=checks))


if __name__ == "__main__":
    main()
