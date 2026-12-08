"""verify.py against the GV reference run: the example report passes, the blank template and a dishonest edit fail."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "reference" / "m4air16-qwen3-0.6b"


def run(tmp: Path, report: str, edit=None) -> tuple[int, str]:
    (tmp / "results").mkdir()
    (tmp / "submission").mkdir()
    shutil.copy(ROOT / "verify.py", tmp)
    for f in REF.glob("*.json"):
        if f.name != "gate.json":
            shutil.copy(f, tmp / "results" / f.name)
    (tmp / "submission" / "REPORT.md").write_text(report, encoding="utf-8")
    if edit:
        edit(tmp)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    p = subprocess.run([sys.executable, str(tmp / "verify.py")], capture_output=True, text=True, encoding="utf-8", env=env)
    return p.returncode, p.stdout + p.stderr


def test_example_report_passes(tmp_path):
    code, out = run(tmp_path, (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8"))
    assert code == 0, out


def test_blank_template_fails(tmp_path):
    code, out = run(tmp_path, (ROOT / "submission" / "REPORT.md").read_text(encoding="utf-8"))
    assert code == 1 and "đã điền" in out


def test_recommending_a_failed_quant_without_saying_so_fails(tmp_path):
    rep = (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8")
    rep = rep.replace("| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 |", "| Bản quant khuyến nghị | Qwen3-0.6B-Q4_K_M |")
    code, out = run(tmp_path, rep)
    assert code == 1 and "TRƯỢT gate" in out


def test_thresholds_written_after_measuring_fail(tmp_path):
    def late(tmp):
        p = tmp / "results" / "quant.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["gate_thresholds"]["file_edited"] = "2026-12-06T23:59:00"
        p.write_text(json.dumps(d), encoding="utf-8")
    code, out = run(tmp_path, (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8"), late)
    assert code == 1 and "ngưỡng viết trước khi đo" in out


def test_closed_loop_sweep_fails(tmp_path):
    def closed(tmp):
        p = tmp / "results" / "sweep.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["load"]["kind"] = "closed-loop, 8 users"
        p.write_text(json.dumps(d), encoding="utf-8")
    code, out = run(tmp_path, (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8"), closed)
    assert code == 1 and "open-loop" in out


def test_sweep_accepts_documented_early_stop_after_slo_miss(tmp_path):
    def early_stop(tmp):
        p = tmp / "results" / "sweep.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["load"]["stop_factor"] = 2.5
        for curve in d["curves"]:
            curve["points"] = [{"rate": 0.1, "ttft_p95_s": 6.0, "n_err": 0, "stable": True}]
            curve["knee_rate"] = None
        p.write_text(json.dumps(d), encoding="utf-8")

    code, out = run(tmp_path, (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8"), early_stop)
    assert code == 0, out
    assert "dừng sớm theo stop-factor" in out


def test_prompt_runs_with_documented_ten_turns_pass_count_check(tmp_path):
    def shorten(tmp):
        p = tmp / "results" / "prompt_order.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["turns_requested"] = 10
        for r in d["runs"]:
            r["turns"] = r["turns"][:10]
        p.write_text(json.dumps(d), encoding="utf-8")

    _, out = run(tmp_path, (ROOT / "reference" / "REPORT-example.md").read_text(encoding="utf-8"), shorten)
    assert "mỗi biến thể ≥ 10 lượt" in out
