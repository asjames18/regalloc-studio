# RegAllocStudio

**A zero-dependency interactive studio for irregular register allocation — live-range swimlanes, coalescing graphs, and what-if tuning around the [`fast-pbqp`](https://github.com/asjames18/fast-pbqp) solver, cutting allocation cost 11.9% to 43.1% vs LLVM-RN across five compiler presets.**

## What Problem Does This Solve?

Register allocation on irregular targets — x86-64 two-address instructions, ARM NEON paired registers, banked VLIW/DSP register files, GPU warp pressure — is a PBQP optimization problem where greedy heuristics leave spills, failed coalescing, and bank stalls on the table, and where the trade-offs are hard to see.

**RegAllocStudio** is a self-contained local web studio (Python standard library server + single-page HTML5 Canvas UI + compiled C++20 `fast-pbqp` solver) for compiler engineers and educators to inspect, tune, and compare allocations:

- **5 irregular compiler presets + custom upload:** x86-64 2-address + call-clobber hot loop, ARMv8-NEON 64/128-bit paired-register aliasing, VLIW-DSP dual-bank MAC FIR filter, GPU-SIMT high-clique warp pressure, and Irregular-RISC restricted sub-classes + coalescing stress. Upload your own `.pbqp` or `.json` IR problems too.
- **Interactive views:** live-range swimlanes (solver / LLVM-RN baseline / highlight-improvements diff), interference & coalescing graph, click/hover VReg inspector.
- **What-if sliders:** physical register count K, spill weight, coalescing/bank weight, and solver budget — re-solved live with independently verified costs.
- **Verified exports:** C99/C++20 `regalloc_plan.h`, raw `.pbqp`, and SVG swimlane diagrams.

## Verified Results (250 ms budget, 0 hard-interference violations)

| Preset | Arch | LLVM-RN Cost (Spills, Coal.) | `fast-pbqp` Cost (Spills, Coal.) | Saving |
| --- | --- | ---: | ---: | ---: |
| `x86_2addr_loop` | x86-64 | 837.4 (22, 0) | **737.5** (15, 5) | **-11.9%** |
| `arm_neon_pairs` | ARMv8-NEON | 960.7 (18, 4) | **691.5** (10, 7) | **-28.0%** |
| `dsp_banked_fir` | VLIW-DSP | 629.5 (9, 2; 6 bank stalls) | **358.1** (7, 9; 0 bank stalls) | **-43.1%** |
| `gpu_warp_pressure` | GPU-SIMT | 945.8 (28, 0) | **816.7** (27, 0) | **-13.7%** |
| `irreg_coalesce_stress` | Irregular-RISC | 1977.0 (21, 4) | **1702.5** (18, 4) | **-13.9%** |

All 6 automated tests pass (presets, what-if sweeps, `.pbqp` round-trip, JSON IR upload, C99 header compile, live HTTP API).

## Quick Start

Requirements: any C++20 compiler (`g++` or `clang++`) and Python 3.10+. **Zero pip or npm packages required.**

```bash
# 1. Build the bundled fast-pbqp solver
make

# 2. Launch the studio on http://127.0.0.1:8766
make serve

# 3. Run the full automated test suite
make test
```

## Architecture

```text
regalloc-studio/
├── solvers/fast_pbqp.cpp   # Bundled PBQP solver (exact reductions + anytime LNS)
├── engine.py               # Presets, .pbqp/.json IR parsers, verifier, C/SVG exporters
├── server.py               # Localhost Python HTTP API & static asset server
├── static/index.html       # Interactive swimlane & graph studio (HTML5 Canvas)
└── tests/test_regalloc_studio.py
```

## Companion Repositories

- **[`asjames18/fast-pbqp`](https://github.com/asjames18/fast-pbqp)** — standalone PBQP solver powering this studio
- **[`asjames18/egraph-lns`](https://github.com/asjames18/egraph-lns)** — zero-unsafe Rust e-graph extractor
- **[`asjames18/fast-minimalloc`](https://github.com/asjames18/fast-minimalloc)** — static memory arena packer

## Contributing

Contributions — LLVM .mir importers, new architecture presets, and visualization improvements — are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).
