#!/usr/bin/env python3
"""RegAllocStudio v0.1 Engine: Irregular Register Allocation & PBQP Solver Wrapper.

Zero external dependencies (Python 3.10+ stdlib + bundled C++20 fast_pbqp binary).
Supports:
  - 5 realistic irregular compiler register-allocation presets (x86-64, ARM NEON pairs,
    VLIW/DSP dual-bank, GPU warp register pressure, irregular coalescing stress)
  - Custom .pbqp and .json IR/interference uploads
  - Live what-if parameter tuning (physical register count K, spill multiplier,
    coalescing/affinity multiplier, solver time budget)
  - Side-by-side LLVM-RN (--mode rn) vs fast-pbqp (--mode fast) solving
  - Independent assignment verification (zero INF violations + exact cost parity)
  - Exports: C99 regalloc_plan.h, raw .pbqp, and publication-ready SVG swimlanes
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SOLVER_BIN = Path(__file__).resolve().parent / "solvers" / "fast_pbqp"
INF = 1e18
INF_THRESH = 1e14


def is_inf(v: float) -> bool:
    return math.isinf(v) or v >= INF_THRESH


@dataclass
class VReg:
    id: int
    name: str
    start: int
    end: int
    reg_class: str
    loop_depth: int
    options: list[str]  # e.g., ["SPILL", "R0", "R1", ...]
    unary: list[float]  # cost per option (INF if disallowed)


@dataclass
class PBQPEdge:
    u: int
    v: int
    kind: str  # "interference" | "coalesce" | "bank_pair" | "mixed"
    weight: float
    matrix: list[list[float]]  # du x dv


@dataclass
class RegAllocProblem:
    id: str
    name: str
    arch: str
    description: str
    vregs: list[VReg]
    edges: list[PBQPEdge]
    phys_regs: list[str]
    horizon: int
    default_reg_count: int
    min_reg_count: int
    max_reg_count: int
    call_sites: list[int] = field(default_factory=list)


def _merge_or_add_edge(
    edge_map: dict[tuple[int, int], PBQPEdge],
    u: int,
    v: int,
    du: int,
    dv: int,
    kind: str,
    weight: float,
    mat: list[list[float]],
) -> None:
    if u == v:
        return
    if u > v:
        u, v = v, u
        du, dv = dv, du
        mat = [[mat[j][i] for j in range(dv)] for i in range(du)]
    key = (u, v)
    if key not in edge_map:
        edge_map[key] = PBQPEdge(u=u, v=v, kind=kind, weight=weight, matrix=mat)
        return
    existing = edge_map[key]
    for a in range(du):
        for b in range(dv):
            if is_inf(existing.matrix[a][b]) or is_inf(mat[a][b]):
                existing.matrix[a][b] = INF
            else:
                existing.matrix[a][b] += mat[a][b]
    if existing.kind != kind:
        existing.kind = "mixed"
    existing.weight = max(existing.weight, weight)


def _intervals_overlap(a: VReg, b: VReg) -> bool:
    return a.start < b.end and b.start < a.end


def _make_x86_2addr_loop(
    reg_count: int = 6,
    spill_scale: float = 1.0,
    coalesce_scale: float = 1.0,
) -> RegAllocProblem:
    """x86-64 hot loop with 2-address copy affinities, call-clobber costs, and callee-saved regs."""
    rng = random.Random(101)
    k = max(3, min(10, int(reg_count)))
    all_regs = ["RAX", "RCX", "RDX", "RSI", "RDI", "RBX", "R12", "R13", "R14", "R15"]
    regs = all_regs[:k]
    n_caller = max(2, (k + 1) // 2)
    options = ["SPILL"] + regs
    horizon = 64
    call_sites = [20, 44]

    n = 28
    vregs: list[VReg] = []
    for i in range(n):
        if i < 6:
            # Loop-carried induction & accumulator vregs (live across most of loop)
            s = rng.randint(0, 6)
            e = rng.randint(52, horizon)
            depth = 2
            base_spill = rng.uniform(55.0, 95.0)
            rclass = "GPR64-Loop"
        elif i < 16:
            # Mid-span temporaries
            s = rng.randint(4, 38)
            e = min(horizon, s + rng.randint(10, 24))
            depth = 1
            base_spill = rng.uniform(22.0, 48.0)
            rclass = "GPR64"
        else:
            # Short-lived expressions / 2-address operands
            s = rng.randint(2, 52)
            e = min(horizon, s + rng.randint(5, 13))
            depth = 1 if rng.random() < 0.7 else 0
            base_spill = rng.uniform(12.0, 28.0)
            rclass = "GPR64-Tmp"

        crosses_call = any(s < cs < e for cs in call_sites)
        unary = [round(base_spill * spill_scale, 2)]
        for r_idx in range(k):
            is_caller = r_idx < n_caller
            cost = 0.0
            if crosses_call and is_caller:
                cost += 16.0  # caller-save spill/reload around call
            if not is_caller:
                cost += 4.5  # callee-save prologue/epilogue tax
            # Irregular x86 constraint: div/shift vregs prefer RAX/RCX slightly
            if i % 7 == 0 and r_idx == 0:
                cost = max(0.0, cost - 2.0)
            unary.append(round(cost, 2))
        vregs.append(VReg(
            id=i, name=f"%v{i}", start=s, end=e,
            reg_class=rclass, loop_depth=depth, options=list(options), unary=unary,
        ))

    edge_map: dict[tuple[int, int], PBQPEdge] = {}
    d = len(options)
    # 1. Interference edges
    for i in range(n):
        for j in range(i + 1, n):
            if _intervals_overlap(vregs[i], vregs[j]):
                mat = [[0.0] * d for _ in range(d)]
                for r in range(1, d):
                    mat[r][r] = INF
                _merge_or_add_edge(edge_map, i, j, d, d, "interference", 0.0, mat)

    # 2. 2-address & PHI coalescing edges (non-interfering pairs)
    non_interf = [
        (i, j) for i in range(n) for j in range(i + 1, n)
        if not _intervals_overlap(vregs[i], vregs[j])
        and abs(vregs[i].end - vregs[j].start) <= 14 or abs(vregs[j].end - vregs[i].start) <= 14
    ]
    rng.shuffle(non_interf)
    for (u, v) in non_interf[:36]:
        if _intervals_overlap(vregs[u], vregs[v]):
            continue
        w = round(rng.uniform(9.0, 22.0) * coalesce_scale, 2)
        mat = [[0.0] * d for _ in range(d)]
        for a in range(d):
            for b in range(d):
                if a == 0 or b == 0:
                    mat[a][b] = round(w * 0.6, 2)  # copy involving spill still costs load/store
                elif a != b:
                    mat[a][b] = w  # MOV instruction needed if not coalesced
        _merge_or_add_edge(edge_map, u, v, d, d, "coalesce", w, mat)

    return RegAllocProblem(
        id="x86_2addr_loop",
        name="x86-64 Hot Loop (2-Addr + Call-Clobber)",
        arch="x86-64",
        description="28 virtual registers in a hot loop with 2-address copy coalescing, caller-save call-clobber penalties, callee-save prologue costs, and loop-weighted spills.",
        vregs=vregs,
        edges=list(edge_map.values()),
        phys_regs=regs,
        horizon=horizon,
        default_reg_count=6,
        min_reg_count=3,
        max_reg_count=10,
        call_sites=call_sites,
    )


def _make_arm_neon_pairs(
    reg_count: int = 8,
    spill_scale: float = 1.0,
    coalesce_scale: float = 1.0,
) -> RegAllocProblem:
    """ARM/NEON paired-register aliasing: 64-bit D_r regs alias 128-bit Q_p = (D_{2p}, D_{2p+1})."""
    rng = random.Random(202)
    k = max(4, min(12, int(reg_count)))
    if k % 2 == 1:
        k += 1
    k = min(12, k)
    n_pairs = k // 2
    d_regs = [f"D{r}" for r in range(k)]
    q_regs = [f"Q{p}(D{2*p}:D{2*p+1})" for p in range(n_pairs)]
    horizon = 56

    n_scalar = 15
    n_wide = 11
    n = n_scalar + n_wide
    vregs: list[VReg] = []
    is_wide: list[bool] = []

    for i in range(n):
        wide = i >= n_scalar
        is_wide.append(wide)
        if wide:
            s = rng.randint(0, 34)
            e = min(horizon, s + rng.randint(12, 26))
            depth = 2 if i % 3 == 0 else 1
            base_spill = rng.uniform(36.0, 75.0)
            opts = ["SPILL"] + q_regs
            unary = [round(base_spill * spill_scale, 2)] + [round(rng.uniform(0.0, 2.5), 2) for _ in q_regs]
            vregs.append(VReg(i, f"%q{i - n_scalar}", s, e, "NEON128-Pair", depth, opts, unary))
        else:
            s = rng.randint(0, 42)
            e = min(horizon, s + rng.randint(8, 20))
            depth = 1 if i % 2 == 0 else 0
            base_spill = rng.uniform(18.0, 44.0)
            opts = ["SPILL"] + d_regs
            unary = [round(base_spill * spill_scale, 2)] + [round(rng.uniform(0.0, 1.5), 2) for _ in d_regs]
            vregs.append(VReg(i, f"%d{i}", s, e, "NEON64", depth, opts, unary))

    edge_map: dict[tuple[int, int], PBQPEdge] = {}
    # 1. Interference with register-pair aliasing!
    for i in range(n):
        for j in range(i + 1, n):
            if not _intervals_overlap(vregs[i], vregs[j]):
                continue
            du = len(vregs[i].options)
            dv = len(vregs[j].options)
            mat = [[0.0] * dv for _ in range(du)]
            if not is_wide[i] and not is_wide[j]:
                for r in range(1, du):
                    mat[r][r] = INF
            elif is_wide[i] and is_wide[j]:
                for p in range(1, du):
                    mat[p][p] = INF
            elif not is_wide[i] and is_wide[j]:
                # i is D_r (1..k), j is Q_p (1..n_pairs) occupying D_{2(p-1)} and D_{2(p-1)+1}
                for p in range(n_pairs):
                    mat[1 + 2 * p][1 + p] = INF
                    mat[1 + 2 * p + 1][1 + p] = INF
            else:
                for p in range(n_pairs):
                    mat[1 + p][1 + 2 * p] = INF
                    mat[1 + p][1 + 2 * p + 1] = INF
            _merge_or_add_edge(edge_map, i, j, du, dv, "interference", 0.0, mat)

    # 2. Lane-extract & copy coalescing affinities
    for i in range(n_scalar):
        for j in range(n_scalar, n):
            if _intervals_overlap(vregs[i], vregs[j]):
                continue
            if abs(vregs[i].start - vregs[j].end) <= 8 or abs(vregs[j].start - vregs[i].end) <= 8:
                du, dv = len(vregs[i].options), len(vregs[j].options)
                w = round(rng.uniform(10.0, 20.0) * coalesce_scale, 2)
                mat = [[0.0] * dv for _ in range(du)]
                for a in range(du):
                    for b in range(dv):
                        if a == 0 or b == 0:
                            mat[a][b] = round(w * 0.5, 2)
                        else:
                            # Zero-cost lane extract if D_{a-1} is a sub-lane of Q_{b-1}
                            lane_d = a - 1
                            pair_q = b - 1
                            if lane_d not in (2 * pair_q, 2 * pair_q + 1):
                                mat[a][b] = w
                _merge_or_add_edge(edge_map, i, j, du, dv, "coalesce", w, mat)

    return RegAllocProblem(
        id="arm_neon_pairs",
        name="ARM NEON Paired-Register Vector Kernel",
        arch="ARMv8-NEON",
        description="26 virtual registers mixing 64-bit D_r and 128-bit paired Q_p=(D_{2p}:D_{2p+1}) classes with sub-register aliasing and zero-cost lane-extract affinities.",
        vregs=vregs,
        edges=list(edge_map.values()),
        phys_regs=d_regs + q_regs,
        horizon=horizon,
        default_reg_count=8,
        min_reg_count=4,
        max_reg_count=12,
    )


def _make_dsp_banked_fir(
    reg_count: int = 8,
    spill_scale: float = 1.0,
    coalesce_scale: float = 1.0,
) -> RegAllocProblem:
    """VLIW/DSP dual-bank register file (Bank A / Bank B) with bank-conflict stall penalties."""
    rng = random.Random(303)
    k = max(4, min(12, int(reg_count)))
    if k % 2 == 1:
        k += 1
    k = min(12, k)
    half = k // 2
    regs = [f"A{r}" for r in range(half)] + [f"B{r}" for r in range(half)]
    options = ["SPILL"] + regs
    d = len(options)
    horizon = 60
    n = 30
    vregs: list[VReg] = []

    for i in range(n):
        s = rng.randint(0, 44)
        e = min(horizon, s + rng.randint(8, 22))
        depth = 2 if i < 10 else 1
        base_spill = rng.uniform(35.0, 80.0) if i < 10 else rng.uniform(18.0, 42.0)
        unary = [round(base_spill * spill_scale, 2)]
        for r in range(k):
            # Accumulators (i < 6) slightly prefer Bank A; coeff pointers (6..11) prefer Bank B
            cost = 0.0
            if i < 6 and r >= half:
                cost = 5.0
            elif 6 <= i < 12 and r < half:
                cost = 5.0
            unary.append(cost)
        rclass = "DSP-Acc" if i < 6 else ("DSP-Coeff" if i < 12 else "DSP-Data")
        vregs.append(VReg(i, f"%dsp{i}", s, e, rclass, depth, list(options), unary))

    edge_map: dict[tuple[int, int], PBQPEdge] = {}
    # 1. Interference
    for i in range(n):
        for j in range(i + 1, n):
            if _intervals_overlap(vregs[i], vregs[j]):
                mat = [[0.0] * d for _ in range(d)]
                for r in range(1, d):
                    mat[r][r] = INF
                _merge_or_add_edge(edge_map, i, j, d, d, "interference", 0.0, mat)

    # 2. Dual-issue MAC operand pairs (interfering operands must be in OPPOSITE banks to avoid stall!)
    interf_pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if _intervals_overlap(vregs[i], vregs[j])]
    rng.shuffle(interf_pairs)
    for (u, v) in interf_pairs[:28]:
        w = round(rng.uniform(14.0, 28.0) * coalesce_scale, 2)
        mat = [[0.0] * d for _ in range(d)]
        for a in range(1, d):
            bank_a = 0 if (a - 1) < half else 1
            for b in range(1, d):
                if a == b:
                    continue
                bank_b = 0 if (b - 1) < half else 1
                if bank_a == bank_b:
                    mat[a][b] = w  # same-bank dual-issue stall!
        _merge_or_add_edge(edge_map, u, v, d, d, "bank_pair", w, mat)

    # 3. Copy coalescing for non-interfering sequential taps
    non_interf = [(i, j) for i in range(n) for j in range(i + 1, n) if not _intervals_overlap(vregs[i], vregs[j])]
    rng.shuffle(non_interf)
    for (u, v) in non_interf[:24]:
        w = round(rng.uniform(8.0, 18.0) * coalesce_scale, 2)
        mat = [[0.0] * d for _ in range(d)]
        for a in range(d):
            for b in range(d):
                if a == 0 or b == 0:
                    mat[a][b] = round(w * 0.5, 2)
                elif a != b:
                    mat[a][b] = w
        _merge_or_add_edge(edge_map, u, v, d, d, "coalesce", w, mat)

    return RegAllocProblem(
        id="dsp_banked_fir",
        name="VLIW/DSP Dual-Bank MAC FIR Filter",
        arch="VLIW-DSP",
        description="30 virtual registers across Bank A and Bank B where dual-issue MAC operands pay bank-conflict stalls if co-located in the same bank, competing with copy coalescing.",
        vregs=vregs,
        edges=list(edge_map.values()),
        phys_regs=regs,
        horizon=horizon,
        default_reg_count=8,
        min_reg_count=4,
        max_reg_count=12,
    )


def _make_gpu_warp_pressure(
    reg_count: int = 6,
    spill_scale: float = 1.0,
    coalesce_scale: float = 1.0,
) -> RegAllocProblem:
    """GPU shader / warp register-pressure kernel with high-clique pressure & loop-weighted spills."""
    rng = random.Random(404)
    k = max(3, min(10, int(reg_count)))
    regs = [f"v{r}" for r in range(k)]
    options = ["SPILL"] + regs
    d = len(options)
    horizon = 52
    n = 34
    vregs: list[VReg] = []

    for i in range(n):
        if i < 10:
            # Hot inner-loop shader coordinates & accumulators (all overlap at mid-kernel!)
            s = rng.randint(4, 14)
            e = rng.randint(36, 48)
            depth = 2
            base_spill = rng.uniform(70.0, 140.0)
            rclass = "VGPR-Hot"
        elif i < 22:
            # Outer-loop texture & lighting values
            s = rng.randint(0, 26)
            e = min(horizon, s + rng.randint(14, 24))
            depth = 1
            base_spill = rng.uniform(22.0, 46.0)
            rclass = "VGPR-Mid"
        else:
            # Cold prologue/epilogue constants (cheap to spill/remat)
            s = rng.randint(0, 38)
            e = min(horizon, s + rng.randint(8, 16))
            depth = 0
            base_spill = rng.uniform(6.0, 16.0)
            rclass = "VGPR-Cold"
        unary = [round(base_spill * spill_scale, 2)] + [0.0] * k
        vregs.append(VReg(i, f"%vgpr{i}", s, e, rclass, depth, list(options), unary))

    edge_map: dict[tuple[int, int], PBQPEdge] = {}
    for i in range(n):
        for j in range(i + 1, n):
            if _intervals_overlap(vregs[i], vregs[j]):
                mat = [[0.0] * d for _ in range(d)]
                for r in range(1, d):
                    mat[r][r] = INF
                _merge_or_add_edge(edge_map, i, j, d, d, "interference", 0.0, mat)

    # Vector-load / texture-fetch adjacency preferences (prefer consecutive VGPRs v_r, v_{r+1})
    interf_pairs = [(i, j) for i in range(n) for j in range(i + 1, n) if _intervals_overlap(vregs[i], vregs[j])]
    rng.shuffle(interf_pairs)
    for (u, v) in interf_pairs[:20]:
        w = round(rng.uniform(10.0, 18.0) * coalesce_scale, 2)
        mat = [[0.0] * d for _ in range(d)]
        for a in range(1, d):
            for b in range(1, d):
                if a == b:
                    continue
                if abs(a - b) != 1:
                    mat[a][b] = w
        _merge_or_add_edge(edge_map, u, v, d, d, "bank_pair", w, mat)

    return RegAllocProblem(
        id="gpu_warp_pressure",
        name="GPU Warp Register-Pressure Kernel",
        arch="GPU-SIMT",
        description="34 VGPR virtual registers with an overlapping hot-loop clique exceeding physical register count, forcing loop-frequency-weighted spill selection and adjacent-VGPR vector-load packing.",
        vregs=vregs,
        edges=list(edge_map.values()),
        phys_regs=regs,
        horizon=horizon,
        default_reg_count=6,
        min_reg_count=3,
        max_reg_count=10,
    )


def _make_irreg_coalesce_stress(
    reg_count: int = 5,
    spill_scale: float = 1.0,
    coalesce_scale: float = 1.0,
) -> RegAllocProblem:
    """Irregular register-class + heavy coalescing stress graph where greedy LLVM-RN loses badly."""
    rng = random.Random(505)
    k = max(3, min(8, int(reg_count)))
    regs = [f"r{r}" for r in range(k)]
    options = ["SPILL"] + regs
    d = len(options)
    horizon = 64
    n = 32
    vregs: list[VReg] = []

    for i in range(n):
        s = rng.randint(0, 46)
        e = min(horizon, s + rng.randint(10, 20))
        depth = 2 if i % 4 == 0 else 1
        base_spill = rng.uniform(40.0, 90.0)
        unary = [round(base_spill * spill_scale, 2)]
        # Irregular class restrictions: some vregs restricted to low or even regs
        restricted = (i % 5 == 0)
        for r in range(k):
            if restricted and r >= max(2, k - 2):
                unary.append(INF)
            else:
                unary.append(round(rng.uniform(0.0, 3.0), 2))
        rclass = "Reg-Restricted" if restricted else "Reg-General"
        vregs.append(VReg(i, f"%t{i}", s, e, rclass, depth, list(options), unary))

    edge_map: dict[tuple[int, int], PBQPEdge] = {}
    for i in range(n):
        for j in range(i + 1, n):
            if _intervals_overlap(vregs[i], vregs[j]):
                mat = [[0.0] * d for _ in range(d)]
                for r in range(1, d):
                    mat[r][r] = INF
                _merge_or_add_edge(edge_map, i, j, d, d, "interference", 0.0, mat)

    # Dense weighted coalescing clusters
    non_interf = [(i, j) for i in range(n) for j in range(i + 1, n) if not _intervals_overlap(vregs[i], vregs[j])]
    rng.shuffle(non_interf)
    for (u, v) in non_interf[:44]:
        w = round(rng.uniform(12.0, 26.0) * coalesce_scale, 2)
        mat = [[0.0] * d for _ in range(d)]
        for a in range(d):
            for b in range(d):
                if a == 0 or b == 0:
                    mat[a][b] = round(w * 0.7, 2)
                elif a != b:
                    mat[a][b] = w
        _merge_or_add_edge(edge_map, u, v, d, d, "coalesce", w, mat)

    return RegAllocProblem(
        id="irreg_coalesce_stress",
        name="Irregular Class + Coalescing Stress",
        arch="Irregular-RISC",
        description="32 virtual registers with restricted sub-classes (INF-disallowed regs) and dense weighted copy-coalescing chains designed to expose greedy heuristic traps.",
        vregs=vregs,
        edges=list(edge_map.values()),
        phys_regs=regs,
        horizon=horizon,
        default_reg_count=5,
        min_reg_count=3,
        max_reg_count=8,
    )


PRESET_BUILDERS = {
    "x86_2addr_loop": _make_x86_2addr_loop,
    "arm_neon_pairs": _make_arm_neon_pairs,
    "dsp_banked_fir": _make_dsp_banked_fir,
    "gpu_warp_pressure": _make_gpu_warp_pressure,
    "irreg_coalesce_stress": _make_irreg_coalesce_stress,
}


def list_presets() -> list[dict[str, Any]]:
    out = []
    for key, builder in PRESET_BUILDERS.items():
        p = builder()
        out.append({
            "id": p.id,
            "name": p.name,
            "arch": p.arch,
            "description": p.description,
            "n_vregs": len(p.vregs),
            "n_edges": len(p.edges),
            "default_reg_count": p.default_reg_count,
            "min_reg_count": p.min_reg_count,
            "max_reg_count": p.max_reg_count,
        })
    return out


def build_preset(
    preset_id: str,
    reg_count: int | None = None,
    spill_scale: float = 1.0,
    coalesce_scale: float = 1.0,
) -> RegAllocProblem:
    if preset_id not in PRESET_BUILDERS:
        raise ValueError(f"Unknown preset '{preset_id}'. Available: {list(PRESET_BUILDERS.keys())}")
    builder = PRESET_BUILDERS[preset_id]
    if reg_count is None:
        return builder(spill_scale=spill_scale, coalesce_scale=coalesce_scale)
    return builder(reg_count=reg_count, spill_scale=spill_scale, coalesce_scale=coalesce_scale)


def parse_pbqp_text(text: str, name: str = "uploaded.pbqp") -> RegAllocProblem:
    """Parse raw fast_pbqp .pbqp text format into a RegAllocProblem."""
    tokens: list[str] = []
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            tokens.extend(line.split())
    if len(tokens) < 2:
        raise ValueError("Invalid PBQP file: expected at least N and M")
    idx = 0

    def next_tok() -> str:
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError("Unexpected end of PBQP input")
        t = tokens[idx]
        idx += 1
        return t

    def parse_num(s: str) -> float:
        if s.lower() in ("inf", "infinity"):
            return INF
        v = float(s)
        return INF if v >= INF_THRESH else v

    n = int(next_tok())
    m = int(next_tok())
    if n <= 0 or n > 500:
        raise ValueError(f"Node count N={n} out of supported studio range [1, 500]")

    vregs: list[VReg] = []
    max_d = 0
    for i in range(n):
        di = int(next_tok())
        if di <= 0 or di > 64:
            raise ValueError(f"Node {i} option count d={di} out of range [1, 64]")
        max_d = max(max_d, di)
        unary = [parse_num(next_tok()) for _ in range(di)]
        opts = ["SPILL"] + [f"R{r}" for r in range(di - 1)] if di > 1 else ["R0"]
        # Synthesize staggered intervals for swimlane view
        s = (i * 3) % 40
        e = s + 16
        vregs.append(VReg(i, f"%n{i}", s, e, "PBQP", 1, opts, unary))

    edges: list[PBQPEdge] = []
    for _ in range(m):
        u = int(next_tok())
        v = int(next_tok())
        du = len(vregs[u].options)
        dv = len(vregs[v].options)
        mat: list[list[float]] = []
        has_inf = False
        has_finite = False
        max_w = 0.0
        for a in range(du):
            row = []
            for b in range(dv):
                val = parse_num(next_tok())
                if is_inf(val):
                    has_inf = True
                elif val > 0.0:
                    has_finite = True
                    max_w = max(max_w, val)
                row.append(val)
            mat.append(row)
        kind = "mixed" if (has_inf and has_finite) else ("interference" if has_inf else "coalesce")
        edges.append(PBQPEdge(u=u, v=v, kind=kind, weight=max_w, matrix=mat))

    phys_regs = [f"R{r}" for r in range(max(1, max_d - 1))]
    return RegAllocProblem(
        id="custom_pbqp",
        name=name,
        arch="Custom-PBQP",
        description=f"Uploaded PBQP instance with {n} nodes and {m} edges.",
        vregs=vregs,
        edges=edges,
        phys_regs=phys_regs,
        horizon=60,
        default_reg_count=len(phys_regs),
        min_reg_count=len(phys_regs),
        max_reg_count=len(phys_regs),
    )


def parse_json_ir(text: str, name: str = "uploaded.json") -> RegAllocProblem:
    """Parse a JSON IR register-allocation specification into a RegAllocProblem."""
    data = json.loads(text)
    if not isinstance(data, dict) or "vregs" not in data:
        raise ValueError("JSON IR must be an object containing 'vregs'")
    phys_regs = list(data.get("phys_regs", ["R0", "R1", "R2", "R3"]))
    options = ["SPILL"] + [str(r) for r in phys_regs]
    d = len(options)
    vregs: list[VReg] = []
    horizon = 1
    for idx, vr in enumerate(data["vregs"]):
        s = int(vr.get("start", idx * 2))
        e = int(vr.get("end", s + 8))
        horizon = max(horizon, e)
        spill = float(vr.get("spill_cost", 30.0))
        unary = vr.get("unary")
        if unary is not None:
            u_costs = [INF if (x is None or x == "INF" or float(x) >= INF_THRESH) else float(x) for x in unary]
            opts = list(vr.get("options", options[: len(u_costs)]))
        else:
            u_costs = [spill] + [0.0] * len(phys_regs)
            opts = list(options)
        vregs.append(VReg(
            id=idx,
            name=str(vr.get("name", f"%v{idx}")),
            start=s,
            end=e,
            reg_class=str(vr.get("reg_class", "GPR")),
            loop_depth=int(vr.get("loop_depth", 1)),
            options=opts,
            unary=u_costs,
        ))

    edge_map: dict[tuple[int, int], PBQPEdge] = {}
    # Automatic interference from overlapping live intervals
    for i in range(len(vregs)):
        for j in range(i + 1, len(vregs)):
            if _intervals_overlap(vregs[i], vregs[j]):
                du, dv = len(vregs[i].options), len(vregs[j].options)
                mat = [[0.0] * dv for _ in range(du)]
                for r in range(1, min(du, dv)):
                    mat[r][r] = INF
                _merge_or_add_edge(edge_map, i, j, du, dv, "interference", 0.0, mat)

    # Explicit coalescing / affinity edges
    for aff in data.get("coalesce", []):
        u, v = int(aff["u"]), int(aff["v"])
        w = float(aff.get("weight", 15.0))
        du, dv = len(vregs[u].options), len(vregs[v].options)
        mat = [[0.0] * dv for _ in range(du)]
        for a in range(du):
            for b in range(dv):
                if a == 0 or b == 0:
                    mat[a][b] = round(w * 0.5, 2)
                elif a != b:
                    mat[a][b] = w
        _merge_or_add_edge(edge_map, u, v, du, dv, "coalesce", w, mat)

    return RegAllocProblem(
        id="custom_json",
        name=str(data.get("name", name)),
        arch=str(data.get("arch", "Custom-IR")),
        description=str(data.get("description", f"Uploaded JSON IR with {len(vregs)} virtual registers.")),
        vregs=vregs,
        edges=list(edge_map.values()),
        phys_regs=phys_regs,
        horizon=horizon,
        default_reg_count=len(phys_regs),
        min_reg_count=len(phys_regs),
        max_reg_count=len(phys_regs),
    )


def serialize_pbqp(prob: RegAllocProblem) -> str:
    """Serialize a RegAllocProblem into fast_pbqp's .pbqp text format."""
    lines = [f"# RegAllocStudio PBQP export: {prob.name} ({prob.arch})", f"{len(prob.vregs)} {len(prob.edges)}"]
    for vr in prob.vregs:
        vals = " ".join("INF" if is_inf(c) else f"{c:.4f}" for c in vr.unary)
        lines.append(f"{len(vr.unary)} {vals}")
    for e in prob.edges:
        flat = []
        for row in e.matrix:
            for c in row:
                flat.append("INF" if is_inf(c) else f"{c:.4f}")
        lines.append(f"{e.u} {e.v} " + " ".join(flat))
    return "\n".join(lines) + "\n"


def verify_assignment(prob: RegAllocProblem, assignment: list[int]) -> dict[str, Any]:
    """Independently verify an assignment and compute detailed compiler cost metrics."""
    n = len(prob.vregs)
    if len(assignment) != n:
        return {"valid": False, "error": f"Assignment length {len(assignment)} != {n}"}

    unary_total = 0.0
    edge_total = 0.0
    spills = 0
    coalesced = 0
    broken_coalesce = 0
    bank_stalls = 0
    node_costs = [0.0] * n
    edge_costs = []

    for i, vr in enumerate(prob.vregs):
        opt = assignment[i]
        if opt < 0 or opt >= len(vr.unary):
            return {"valid": False, "error": f"Node {i} option {opt} out of range"}
        c = vr.unary[opt]
        if is_inf(c):
            return {"valid": False, "error": f"Node {i} assigned forbidden INF option {opt}"}
        unary_total += c
        node_costs[i] += c
        if vr.options[opt] == "SPILL":
            spills += 1

    for e in prob.edges:
        au, av = assignment[e.u], assignment[e.v]
        c = e.matrix[au][av]
        if is_inf(c):
            return {"valid": False, "error": f"Hard interference violation on edge ({e.u},{e.v}) options ({au},{av})"}
        edge_total += c
        node_costs[e.u] += c * 0.5
        node_costs[e.v] += c * 0.5
        edge_costs.append(round(c, 4))
        if e.kind == "coalesce":
            if c <= 1e-6:
                coalesced += 1
            else:
                broken_coalesce += 1
        elif e.kind in ("bank_pair", "mixed") and c > 1e-6:
            bank_stalls += 1

    total = unary_total + edge_total
    return {
        "valid": True,
        "total_cost": round(total, 6),
        "unary_cost": round(unary_total, 4),
        "edge_cost": round(edge_total, 4),
        "spills": spills,
        "coalesced": coalesced,
        "broken_coalesce": broken_coalesce,
        "bank_stalls": bank_stalls,
        "node_costs": [round(x, 2) for x in node_costs],
        "edge_costs": edge_costs,
    }


def _run_solver(pbqp_path: Path, mode: str, time_ms: int, seed: int = 42) -> dict[str, Any]:
    if not SOLVER_BIN.exists():
        raise RuntimeError(f"fast_pbqp binary missing at {SOLVER_BIN}")
    cmd = [str(SOLVER_BIN), str(pbqp_path), "--mode", mode, "--time-ms", str(time_ms), "--seed", str(seed)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(10, time_ms / 1000.0 + 5.0))
    if proc.returncode != 0:
        raise RuntimeError(f"fast_pbqp ({mode}) failed rc={proc.returncode}: {proc.stderr.strip()}")
    return json.loads(proc.stdout.strip())


def solve_problem(prob: RegAllocProblem, time_ms: int = 250) -> dict[str, Any]:
    """Run both LLVM-RN baseline and fast-pbqp, independently verify both, and return full UI payload."""
    time_ms = max(20, min(3000, int(time_ms)))
    pbqp_text = serialize_pbqp(prob)
    with tempfile.NamedTemporaryFile("w", suffix=".pbqp", delete=False) as tf:
        tf.write(pbqp_text)
        tmp_path = Path(tf.name)
    try:
        rn_raw = _run_solver(tmp_path, mode="rn", time_ms=time_ms)
        fast_raw = _run_solver(tmp_path, mode="fast", time_ms=time_ms)
    finally:
        tmp_path.unlink(missing_ok=True)

    rn_ver = verify_assignment(prob, rn_raw["assignment"]) if rn_raw.get("assignment") else {"valid": False}
    fast_ver = verify_assignment(prob, fast_raw["assignment"]) if fast_raw.get("assignment") else {"valid": False}

    # Check exact cost parity with solver
    if rn_ver.get("valid") and rn_raw.get("cost") is not None:
        if abs(rn_ver["total_cost"] - float(rn_raw["cost"])) > 1e-2:
            raise RuntimeError(f"RN verifier mismatch: {rn_ver['total_cost']} vs {rn_raw['cost']}")
    if fast_ver.get("valid") and fast_raw.get("cost") is not None:
        if abs(fast_ver["total_cost"] - float(fast_raw["cost"])) > 1e-2:
            raise RuntimeError(f"fast_pbqp verifier mismatch: {fast_ver['total_cost']} vs {fast_raw['cost']}")

    rn_cost = rn_ver.get("total_cost")
    fast_cost = fast_ver.get("total_cost")
    cost_saving_pct = 0.0
    if rn_cost and rn_cost > 1e-9 and fast_cost is not None:
        cost_saving_pct = round((rn_cost - fast_cost) / rn_cost * 100.0, 2)

    changed_vregs = []
    if rn_ver.get("valid") and fast_ver.get("valid"):
        for i in range(len(prob.vregs)):
            if rn_raw["assignment"][i] != fast_raw["assignment"][i]:
                changed_vregs.append(i)

    return {
        "problem": {
            "id": prob.id,
            "name": prob.name,
            "arch": prob.arch,
            "description": prob.description,
            "horizon": prob.horizon,
            "phys_regs": prob.phys_regs,
            "call_sites": prob.call_sites,
            "default_reg_count": prob.default_reg_count,
            "min_reg_count": prob.min_reg_count,
            "max_reg_count": prob.max_reg_count,
            "vregs": [
                {
                    "id": vr.id,
                    "name": vr.name,
                    "start": vr.start,
                    "end": vr.end,
                    "reg_class": vr.reg_class,
                    "loop_depth": vr.loop_depth,
                    "options": vr.options,
                    "spill_cost": None if is_inf(vr.unary[0]) else vr.unary[0],
                }
                for vr in prob.vregs
            ],
            "edges": [
                {"u": e.u, "v": e.v, "kind": e.kind, "weight": e.weight}
                for e in prob.edges
            ],
        },
        "llvm_rn": {
            "status": rn_raw["status"],
            "time_ms": round(float(rn_raw["time_ms"]), 3),
            "assignment": rn_raw["assignment"],
            "labels": [prob.vregs[i].options[a] for i, a in enumerate(rn_raw["assignment"])] if rn_raw["assignment"] else [],
            "verified": rn_ver,
        },
        "fast_pbqp": {
            "status": fast_raw["status"],
            "proven_optimal": bool(fast_raw["proven_optimal"]),
            "time_ms": round(float(fast_raw["time_ms"]), 3),
            "kernel_nodes": int(fast_raw["kernel_nodes"]),
            "kernel_edges": int(fast_raw["kernel_edges"]),
            "reduced_nodes": int(fast_raw["reduced_nodes"]),
            "lns_iters": int(fast_raw["lns_iters"]),
            "assignment": fast_raw["assignment"],
            "labels": [prob.vregs[i].options[a] for i, a in enumerate(fast_raw["assignment"])] if fast_raw["assignment"] else [],
            "verified": fast_ver,
        },
        "comparison": {
            "cost_saving_pct": cost_saving_pct,
            "cost_delta": round((rn_cost - fast_cost), 2) if (rn_cost is not None and fast_cost is not None) else 0.0,
            "spills_saved": (rn_ver.get("spills", 0) - fast_ver.get("spills", 0)),
            "coalesced_gained": (fast_ver.get("coalesced", 0) - rn_ver.get("coalesced", 0)),
            "changed_vregs": changed_vregs,
        },
    }


def export_c_header(prob: RegAllocProblem, result: dict[str, Any]) -> str:
    """Export verified C99/C++20 register allocation map header (regalloc_plan.h)."""
    fp = result["fast_pbqp"]
    ver = fp["verified"]
    rn_ver = result["llvm_rn"]["verified"]
    lines = [
        "/* Auto-generated by RegAllocStudio v0.1 (powered by fast-pbqp) */",
        f"/* Problem: {prob.name} ({prob.arch}) */",
        f"/* Status: {fp['status']} | Verified Cost: {ver['total_cost']:.2f} "
        f"(vs LLVM-RN {rn_ver['total_cost']:.2f}, -{result['comparison']['cost_saving_pct']:.2f}%) */",
        f"/* Spills: {ver['spills']} | Coalesced: {ver['coalesced']} | Bank Stalls: {ver['bank_stalls']} */",
        "#ifndef REGALLOC_PLAN_H",
        "#define REGALLOC_PLAN_H",
        "",
        "#include <stdint.h>",
        "",
        "typedef struct {",
        "    uint16_t vreg_id;",
        "    const char* vreg_name;",
        "    const char* phys_reg;   /* \"SPILL\" if assigned to stack slot */",
        "    int16_t spill_slot;     /* >=0 if spilled, -1 if in register */",
        "    uint16_t live_start;",
        "    uint16_t live_end;",
        "} RegAllocEntry;",
        "",
        f"#define REGALLOC_VREG_COUNT {len(prob.vregs)}",
        f"#define REGALLOC_SPILL_SLOTS {ver['spills']}",
        "",
        "static const RegAllocEntry REGALLOC_PLAN[REGALLOC_VREG_COUNT] = {",
    ]
    spill_slot = 0
    for i, vr in enumerate(prob.vregs):
        lbl = fp["labels"][i]
        slot = -1
        if lbl == "SPILL":
            slot = spill_slot
            spill_slot += 1
        lines.append(
            f'    {{{vr.id}, "{vr.name}", "{lbl}", {slot}, {vr.start}, {vr.end}}},'
        )
    lines.extend([
        "};",
        "",
        "#endif /* REGALLOC_PLAN_H */",
        "",
    ])
    return "\n".join(lines)


def export_svg_swimlane(prob: RegAllocProblem, result: dict[str, Any]) -> str:
    """Export publication-ready SVG live-range swimlane diagram."""
    fp = result["fast_pbqp"]
    labels = fp["labels"]
    ver = fp["verified"]
    lanes = ["SPILL"] + prob.phys_regs
    palette = [
        "#38bdf8", "#34d399", "#a78bfa", "#fbbf24", "#f472b6",
        "#2dd4bf", "#fb923c", "#818cf8", "#4ade80", "#e879f9",
        "#60a5fa", "#facc15",
    ]
    row_h = 26
    pad_l, pad_r, pad_t, pad_b = 140, 30, 56, 30
    w = 880
    h = pad_t + len(lanes) * row_h + pad_b
    plot_w = w - pad_l - pad_r

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
        f'<rect width="{w}" height="{h}" fill="#0f172a"/>',
        f'<text x="16" y="24" fill="#f8fafc" font-family="monospace" font-size="14" font-weight="bold">'
        f'RegAllocStudio — {prob.name} ({fp["status"]}, cost={ver["total_cost"]:.1f}, '
        f'-{result["comparison"]["cost_saving_pct"]:.1f}% vs LLVM-RN)</text>',
        f'<text x="16" y="42" fill="#94a3b8" font-family="monospace" font-size="11">'
        f'Spills: {ver["spills"]} | Coalesced: {ver["coalesced"]} | Broken Copies: {ver["broken_coalesce"]} | '
        f'Solve: {fp["time_ms"]:.1f} ms</text>',
    ]
    for li, lane in enumerate(lanes):
        y = pad_t + li * row_h
        bg = "#1e1b2e" if lane == "SPILL" else ("#1e293b" if li % 2 == 0 else "#162033")
        parts.append(f'<rect x="{pad_l}" y="{y}" width="{plot_w}" height="{row_h - 2}" fill="{bg}" rx="3"/>')
        lbl_col = "#f87171" if lane == "SPILL" else "#cbd5e1"
        parts.append(
            f'<text x="{pad_l - 8}" y="{y + 16}" fill="{lbl_col}" font-family="monospace" '
            f'font-size="11" text-anchor="end">{lane}</text>'
        )

    lane_idx = {name: i for i, name in enumerate(lanes)}
    for i, vr in enumerate(prob.vregs):
        lbl = labels[i]
        li = lane_idx.get(lbl, 0)
        y = pad_t + li * row_h + 3
        x1 = pad_l + (vr.start / max(1, prob.horizon)) * plot_w
        bw = max(8.0, ((vr.end - vr.start) / max(1, prob.horizon)) * plot_w)
        col = "#ef4444" if lbl == "SPILL" else palette[li % len(palette)]
        parts.append(
            f'<rect x="{x1:.1f}" y="{y}" width="{bw:.1f}" height="{row_h - 8}" '
            f'fill="{col}" fill-opacity="0.82" stroke="#0f172a" stroke-width="1" rx="3"/>'
        )
        if bw >= 28:
            parts.append(
                f'<text x="{x1 + 4:.1f}" y="{y + 13}" fill="#0f172a" font-family="monospace" '
                f'font-size="10" font-weight="bold">{vr.name}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)
