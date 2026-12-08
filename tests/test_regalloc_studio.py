#!/usr/bin/env python3
"""Automated end-to-end verification suite for RegAllocStudio v0.1."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import engine  # noqa: E402
import server  # noqa: E402


def test_1_all_presets() -> dict:
    print("[1/6] Testing all 5 irregular compiler presets (LLVM-RN vs fast-pbqp)...")
    presets = engine.list_presets()
    assert len(presets) == 5, f"Expected 5 presets, got {len(presets)}"
    summary = []
    for p in presets:
        prob = engine.build_preset(p["id"])
        res = engine.solve_problem(prob, time_ms=250)
        rn = res["llvm_rn"]["verified"]
        fp = res["fast_pbqp"]["verified"]
        assert rn["valid"], f"{p['id']} RN invalid: {rn}"
        assert fp["valid"], f"{p['id']} fast-pbqp invalid: {fp}"
        assert fp["total_cost"] <= rn["total_cost"] + 1e-6, (
            f"{p['id']} fast-pbqp ({fp['total_cost']}) worse than RN ({rn['total_cost']})"
        )
        summary.append({
            "id": p["id"],
            "arch": p["arch"],
            "n_vregs": len(prob.vregs),
            "n_edges": len(prob.edges),
            "rn_cost": rn["total_cost"],
            "fast_cost": fp["total_cost"],
            "saving_pct": res["comparison"]["cost_saving_pct"],
            "rn_spills": rn["spills"],
            "fast_spills": fp["spills"],
            "rn_coalesced": rn["coalesced"],
            "fast_coalesced": fp["coalesced"],
            "fast_time_ms": res["fast_pbqp"]["time_ms"],
            "status": res["fast_pbqp"]["status"],
        })
        print(
            f"  OK {p['id']:22s} | RN={rn['total_cost']:7.1f} -> FAST={fp['total_cost']:7.1f} "
            f"(-{res['comparison']['cost_saving_pct']:4.1f}%) | spills {rn['spills']}->{fp['spills']}"
        )
    return {"presets": summary}


def test_2_what_if_sweeps() -> None:
    print("[2/6] Testing what-if parameter sweeps (register count K & weights)...")
    p_low = engine.build_preset("x86_2addr_loop", reg_count=4)
    p_high = engine.build_preset("x86_2addr_loop", reg_count=9)
    r_low = engine.solve_problem(p_low, time_ms=150)
    r_high = engine.solve_problem(p_high, time_ms=150)
    assert r_low["fast_pbqp"]["verified"]["valid"]
    assert r_high["fast_pbqp"]["verified"]["valid"]
    assert r_high["fast_pbqp"]["verified"]["spills"] < r_low["fast_pbqp"]["verified"]["spills"], (
        "Expected fewer spills with 9 registers than 4 registers"
    )
    assert r_high["fast_pbqp"]["verified"]["total_cost"] < r_low["fast_pbqp"]["verified"]["total_cost"]

    p_heavy = engine.build_preset("dsp_banked_fir", reg_count=8, spill_scale=2.0, coalesce_scale=1.5)
    r_heavy = engine.solve_problem(p_heavy, time_ms=150)
    assert r_heavy["fast_pbqp"]["verified"]["valid"]
    print(
        f"  OK x86 K=4 spills={r_low['fast_pbqp']['verified']['spills']} -> "
        f"K=9 spills={r_high['fast_pbqp']['verified']['spills']} | DSP scaled valid"
    )


def test_3_pbqp_roundtrip() -> None:
    print("[3/6] Testing .pbqp export -> parse -> solve round-trip...")
    orig = engine.build_preset("arm_neon_pairs", reg_count=6)
    pbqp_txt = engine.serialize_pbqp(orig)
    parsed = engine.parse_pbqp_text(pbqp_txt, name="roundtrip.pbqp")
    assert len(parsed.vregs) == len(orig.vregs)
    assert len(parsed.edges) == len(orig.edges)
    r1 = engine.solve_problem(orig, time_ms=150)
    r2 = engine.solve_problem(parsed, time_ms=150)
    assert abs(r1["fast_pbqp"]["verified"]["total_cost"] - r2["fast_pbqp"]["verified"]["total_cost"]) < 1e-3
    print(f"  OK PBQP round-trip exact cost parity ({r1['fast_pbqp']['verified']['total_cost']:.2f})")


def test_4_json_ir_upload() -> None:
    print("[4/6] Testing custom JSON IR upload parsing & solving...")
    sample_ir = {
        "name": "mini_kernel",
        "arch": "RISC-V",
        "phys_regs": ["t0", "t1", "t2"],
        "vregs": [
            {"name": "%a", "start": 0, "end": 10, "spill_cost": 50},
            {"name": "%b", "start": 2, "end": 12, "spill_cost": 40},
            {"name": "%c", "start": 4, "end": 14, "spill_cost": 60},
            {"name": "%d", "start": 10, "end": 20, "spill_cost": 35},
            {"name": "%e", "start": 12, "end": 22, "spill_cost": 30},
        ],
        "coalesce": [
            {"u": 0, "v": 3, "weight": 20},
            {"u": 1, "v": 4, "weight": 15},
        ],
    }
    prob = engine.parse_json_ir(json.dumps(sample_ir), name="mini_kernel.json")
    res = engine.solve_problem(prob, time_ms=150)
    fp = res["fast_pbqp"]["verified"]
    assert fp["valid"]
    assert fp["spills"] == 0, f"Expected 0 spills on 3-colorable mini_kernel, got {fp['spills']}"
    assert fp["coalesced"] == 2, f"Expected both copies coalesced, got {fp['coalesced']}"
    assert fp["total_cost"] == 0.0, f"Expected exact 0.0 cost, got {fp['total_cost']}"
    print("  OK JSON IR solved to exact 0.0 cost (0 spills, 2/2 copies coalesced)")


def test_5_exports_and_c99_compile() -> None:
    print("[5/6] Testing C99 header compile check, .pbqp export, and SVG export...")
    prob = engine.build_preset("dsp_banked_fir")
    res = engine.solve_problem(prob, time_ms=150)

    hdr = engine.export_c_header(prob, res)
    assert "REGALLOC_PLAN_H" in hdr and "REGALLOC_PLAN[" in hdr
    with tempfile.TemporaryDirectory() as td:
        hpath = Path(td) / "regalloc_plan.h"
        cpath = Path(td) / "check.c"
        hpath.write_text(hdr)
        cpath.write_text('#include "regalloc_plan.h"\nint main(void){ return (int)REGALLOC_PLAN[0].vreg_id; }\n')
        proc = subprocess.run(["gcc", "-std=c99", "-Wall", "-Wextra", "-fsyntax-only", str(cpath)], capture_output=True, text=True)
        assert proc.returncode == 0, f"C99 header failed gcc check: {proc.stderr}"

    svg = engine.export_svg_swimlane(prob, res)
    assert svg.startswith("<svg ") and svg.endswith("</svg>") and "RegAllocStudio" in svg
    print("  OK C99 regalloc_plan.h passed gcc -std=c99 -Wall -Wextra; SVG valid")


def test_6_http_server_e2e() -> None:
    print("[6/6] Testing live HTTP server endpoints (/ /api/health /api/presets /api/solve /api/export)...")
    srv = ThreadingHTTPServer(("127.0.0.1", 0), server.RegAllocHandler)
    srv.quiet = True  # type: ignore[attr-defined]
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # GET /
        with urllib.request.urlopen(f"{base}/", timeout=5) as r:
            assert r.status == 200
            html = r.read().decode("utf-8")
            assert "RegAllocStudio" in html and "<canvas" in html

        # GET /api/health
        with urllib.request.urlopen(f"{base}/api/health", timeout=5) as r:
            h = json.loads(r.read())
            assert h["ok"] is True and h["solver_ready"] is True and h["presets_count"] == 5

        # GET /api/presets
        with urllib.request.urlopen(f"{base}/api/presets", timeout=5) as r:
            pr = json.loads(r.read())
            assert len(pr["presets"]) == 5

        # POST /api/solve
        req = urllib.request.Request(
            f"{base}/api/solve",
            data=json.dumps({"preset": "dsp_banked_fir", "reg_count": 8, "time_ms": 150}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            sol = json.loads(r.read())
            assert sol["fast_pbqp"]["verified"]["valid"] is True
            assert sol["comparison"]["cost_saving_pct"] > 20.0

        # POST /api/export (c_header, pbqp, svg)
        for fmt in ("c_header", "pbqp", "svg"):
            req = urllib.request.Request(
                f"{base}/api/export",
                data=json.dumps({"preset": "x86_2addr_loop", "export_format": fmt, "time_ms": 100}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                assert r.status == 200
                body = r.read().decode("utf-8")
                assert len(body) > 100

        # Bad preset -> 400
        req = urllib.request.Request(
            f"{base}/api/solve",
            data=json.dumps({"preset": "nonexistent"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req, timeout=5)
            raise AssertionError("Expected 400 for nonexistent preset")
        except urllib.error.HTTPError as e:
            assert e.code == 400
        print("  OK All HTTP endpoints & error handling verified")
    finally:
        srv.shutdown()
        srv.server_close()
        th.join(timeout=2)


def main() -> int:
    t0 = time.perf_counter()
    results = test_1_all_presets()
    test_2_what_if_sweeps()
    test_3_pbqp_roundtrip()
    test_4_json_ir_upload()
    test_5_exports_and_c99_compile()
    test_6_http_server_e2e()
    dt = time.perf_counter() - t0
    results["elapsed_sec"] = round(dt, 2)
    results["tests_passed"] = 6
    results["tests_total"] = 6
    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL 6/6 TESTS PASSED in {dt:.2f}s. Saved results.json.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
