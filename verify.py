#!/usr/bin/env python3
"""LAB 22 · kiểm tra deliverable. Không chấm ai nhanh hơn: chỉ kiểm tra số đo đủ, tái lập được, và REPORT khớp số.

  python verify.py            # in PASS / FAIL / INFO cho từng mục, exit 1 nếu có FAIL

Không phụ thuộc công cụ: nếu bạn đo bằng engine khác (Ollama, MLX, vLLM…), ghi kết quả vào results/*.json
theo cùng các trường bên dưới (xem README, mục "Định dạng results") là verify.py đọc được.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES, SUB = ROOT / "results", ROOT / "submission"
out: list[tuple[str, str, str]] = []

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def rec(status: str, item: str, msg: str = "") -> None:
    out.append((status, item, msg))


def load(name: str) -> dict | None:
    p = RES / name
    if not p.exists():
        rec("FAIL", name, "chưa có file")
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        rec("FAIL", name, f"JSON hỏng: {e}")
        return None


def check_kv(d: dict) -> None:
    rows = [r for r in d.get("calc", []) if r.get("bytes_per_token_f16")]
    rec("PASS" if len(rows) >= 3 else "FAIL", "1 · KV calculator", f"{len(rows)} config tính được (cần ≥ 3)")
    checks = [c for c in d.get("server_checks", []) if c.get("server_mib") is not None]
    if not checks:
        rec("FAIL", "1 · khớp server", "chưa có lần đối chiếu nào với số server báo (server_checks[].server_mib)")
        return
    worst = max(abs(c.get("diff_pct") or 0) for c in checks)
    rec("PASS" if worst <= 2 else "FAIL", "1 · khớp server", f"{len(checks)} lần đối chiếu, lệch lớn nhất {worst:.2f} % (cần ≤ 2 %)")


def check_prompt(d: dict) -> None:
    runs = d.get("runs", [])
    layouts = {r.get("layout") for r in runs}
    ok_layouts = {"A", "B"} <= layouts
    required_turns = 10 if d.get("turns_requested") == 10 else 20
    short = [r.get("variant") for r in runs
             if len([t for t in r.get("turns", []) if t.get("ttft_s") is not None]) < required_turns]
    rec("PASS" if ok_layouts else "FAIL", "2 · thứ tự prompt", f"bố cục đã đo: {sorted(x for x in layouts if x)} (cần A và B)")
    rec("PASS" if not short else "FAIL", "2 · đủ lượt",
        f"mỗi biến thể ≥ {required_turns} lượt" if not short else f"thiếu lượt (cần ≥ {required_turns}): {short}")
    has_cache = all(any(t.get("cache_n") is not None for t in r.get("turns", [])) for r in runs) if runs else False
    rec("PASS" if has_cache else "INFO", "2 · cache_n", "có số token lấy từ cache mỗi lượt" if has_cache
        else "không có cache_n: ghi trong REPORT bạn biết cache có dùng hay không bằng cách nào")
    if d.get("trim_demo"):
        rec("INFO", "2 · trim demo", "đã chạy thí nghiệm tuỳ chọn --trim-demo")


def check_quant(d: dict) -> None:
    rows = d.get("rows", [])
    rec("PASS" if len(rows) >= 2 else "FAIL", "3 · quant ladder", f"{len(rows)} bản quant (cần ≥ 2)")
    rep = [r.get("model") for r in rows if (r.get("repeats") or 0) < 3]
    rec("PASS" if not rep else "FAIL", "3 · lặp lại", "mọi số tốc độ có ≥ 3 lần lặp" if not rep else f"lặp < 3: {rep}")
    miss = [r.get("model") for r in rows if (r.get("kld") or {}).get("mean_kld") is None or (r.get("vi") or {}).get("score_pct") is None]
    rec("PASS" if not miss else "FAIL", "3 · cửa 1 + cửa 3", "có KLD và điểm tiếng Việt cho mọi bản" if not miss else f"thiếu: {miss}")
    g = d.get("gate_thresholds") or {}
    if not all(g.get(k) is not None for k in ("max_mean_kld", "min_same_top_pct", "max_vi_drop_pts")):
        rec("FAIL", "3 · ngưỡng gate", "chưa ghi ngưỡng gate (submission/gate.json)")
    else:
        when = g.get("file_edited")
        try:
            before = datetime.fromisoformat(when) <= datetime.fromisoformat(d["created"][:19]) if when else None
        except (ValueError, KeyError):
            before = None
        rec("PASS" if before is not False else "FAIL", "3 · ngưỡng viết trước khi đo",
            f"gate.json sửa lần cuối {when}, số đo lúc {d.get('created', '?')[:19]}" if when else "có ngưỡng")
        if not g.get("why"):
            rec("INFO", "3 · lý do ngưỡng", "nên có một câu 'why' trong gate.json")


def check_sweep(d: dict) -> None:
    load_ = d.get("load", {})
    rec("PASS" if "open" in str(load_.get("kind", "")).lower() else "FAIL", "4 · open-loop", f"kiểu tải: {load_.get('kind', '?')}")
    slo = d.get("slo") or {}
    rec("PASS" if slo.get("ttft_p95_s") else "FAIL", "4 · SLO", f"SLO: {slo}")
    curves = d.get("curves", [])
    nps = [c.get("np") for c in curves]
    rec("PASS" if len(curves) >= 2 else "FAIL", "4 · số slot", f"-np đã đo: {nps} (cần ≥ 2 mức)")
    thin = [c for c in curves if len(c.get("points", [])) < 4]
    stop_factor = load_.get("stop_factor", 2.5)
    slo_ttft = slo.get("ttft_p95_s")
    early_stopped = [
        c for c in thin
        if c.get("points") and slo_ttft
        and (c["points"][-1].get("ttft_p95_s") or 0) > stop_factor * slo_ttft
    ]
    if not thin:
        rec("PASS", "4 · số mức tải", "mỗi đường ≥ 4 mức rate")
    elif len(early_stopped) == len(thin):
        rec("INFO", "4 · số mức tải",
            f"dừng sớm theo stop-factor {stop_factor:g} sau khi p95 vượt ngưỡng; các đường: {[c.get('np') for c in thin]}")
    else:
        rec("FAIL", "4 · số mức tải",
            f"< 4 mức rate và không phải tất cả đều dừng sớm theo stop-factor: {[c.get('np') for c in thin]}")
    rec("PASS" if all("knee_rate" in c for c in curves) and curves else "FAIL", "4 · knee", f"knee: {[c.get('knee_rate') for c in curves]}")


def check_report(kv, po, qu, sw) -> None:
    p = SUB / "REPORT.md"
    if not p.exists():
        rec("FAIL", "REPORT", "chưa có submission/REPORT.md")
        return
    t = p.read_text(encoding="utf-8")
    left = re.findall(r"\[điền[^\]]*\]", t)
    rec("PASS" if not left else "FAIL", "REPORT · đã điền", "không còn ô [điền …]" if not left else f"còn {len(left)} ô: {left[:3]}")
    for sec in ("Khuyến nghị", "KV", "Thứ tự prompt", "Quant", "Knee", "Giới hạn"):
        rec("PASS" if re.search(rf"^#+ .*{sec}", t, re.M | re.I) else "FAIL", f"REPORT · mục {sec}", "")
    nums = {n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", t)}

    def appears(v: float | None, digits=(0, 1, 2, 3)) -> bool:
        if v is None:
            return False
        return any(f"{v:.{d}f}" in nums for d in digits)

    if sw:
        ks = [c.get("knee_rate") for c in sw.get("curves", []) if c.get("knee_rate") is not None]
        rec("PASS" if not ks or any(appears(k) for k in ks) else "FAIL", "REPORT · số knee", "REPORT có ít nhất một giá trị knee của results/sweep.json"
            if not ks or any(appears(k) for k in ks) else f"không thấy knee nào trong {ks} ở REPORT")
    if qu and qu.get("rows"):
        named = [r for r in qu["rows"] if r.get("model", "").replace(".gguf", "") in t]
        rec("PASS" if named else "FAIL", "REPORT · tên bản quant", "REPORT nêu tên bản quant khuyến nghị" if named else "không thấy tên file quant nào")
        tg_ok = any(appears(r.get("tg128_tok_s"), (0, 1)) for r in qu["rows"])
        rec("PASS" if tg_ok else "FAIL", "REPORT · số tốc độ", "có tg t/s khớp results/quant.json" if tg_ok else "không thấy tg t/s nào khớp results/quant.json")
        failed = [r["model"].replace(".gguf", "") for r in qu["rows"] if not (r.get("gate") or {}).get("pass")]
        row = re.search(r"Bản quant khuyến nghị\s*\|\s*([^|\n]+)\|", t, re.I)
        if row:  # the table row is the authoritative answer
            cell = row.group(1)
            bad = [f for f in failed if f in cell]
            ok = not bad or re.search(r"trượt|không qua|fail", cell, re.I)
            rec("PASS" if ok else "FAIL", "REPORT · gate", "bản khuyến nghị qua gate (hoặc ghi rõ là trượt)" if ok
                else f"bản khuyến nghị {bad[0]} đã TRƯỢT gate trong results/quant.json mà ô khuyến nghị không nói rõ")
        else:
            rec_line = next((ln for ln in t.splitlines() if re.search(r"khuyến nghị", ln, re.I) and any(f in ln for f in failed)), None)
            if rec_line and not re.search(r"trượt|không qua|fail", rec_line, re.I):
                rec("FAIL", "REPORT · gate", f"dòng khuyến nghị nêu bản đã TRƯỢT gate mà không nói rõ: “{rec_line.strip()[:90]}”")
            else:
                rec("PASS", "REPORT · gate", "khuyến nghị không lấy bản trượt gate làm mặc định (hoặc nói rõ là trượt)")
    if po and po.get("runs"):
        med = [r.get("ttft_median_s") for r in po["runs"]]
        ms_ok = any(appears(m * 1000, (0,)) or appears(m, (1, 2)) for m in med if m)
        rec("PASS" if ms_ok else "FAIL", "REPORT · số TTFT", "REPORT có TTFT trung vị khớp results/prompt_order.json" if ms_ok else f"không thấy TTFT trung vị {[round(m * 1000) for m in med if m]} ms")


def main() -> int:
    kv, po, qu, sw = (load(n) for n in ("kv.json", "prompt_order.json", "quant.json", "sweep.json"))
    for d, f in ((kv, check_kv), (po, check_prompt), (qu, check_quant), (sw, check_sweep)):
        if d is not None:
            f(d)
    check_report(kv, po, qu, sw)
    for s, item, msg in out:
        mark = {"PASS": "\033[32mPASS\033[0m", "FAIL": "\033[31mFAIL\033[0m", "INFO": "\033[33mINFO\033[0m"}[s] if sys.stdout.isatty() else s
        print(f"{mark}  {item:<32} {msg}")
    n_fail = sum(s == "FAIL" for s, _, _ in out)
    print(f"\n{sum(s == 'PASS' for s, _, _ in out)} PASS · {n_fail} FAIL · {sum(s == 'INFO' for s, _, _ in out)} INFO")
    print("verify.py chỉ kiểm tra deliverable có đủ và khớp nhau; điểm do TA chấm theo RUBRIC.md.")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
