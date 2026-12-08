# Contributing to RegAllocStudio

Thanks for helping improve RegAllocStudio!

## Development Setup

Requirements: any C++20 compiler (`g++` or `clang++`) and Python 3.10+.

```bash
make
make test
make serve   # http://127.0.0.1:8766
```

## Guidelines

- **Keep it zero-dependency:** Python standard library only; the bundled `solvers/fast_pbqp.cpp` must compile standalone with `-Wall -Wextra -Werror`.
- **Verify every allocation:** Preset or exporter changes must keep the independent verifier at exact cost parity and pass `make test`.
- **New presets need numbers:** Include LLVM-RN baseline vs solver cost, spills, and coalescing counts.
