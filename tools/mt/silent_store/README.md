# Cross-CCD Silent-Store Pass (Untrained, Static Coherence Filter)

An LLVM 23 module pass plugin (`silent.cpp`, registered at `OptimizerLast`) that removes
redundant same-value scalar stores to statically cross-CCD multi-writer cache lines in
multithreaded cycle-driven RTL simulators (GSIM-mt `Model` layout).

## Mechanism

On multi-CCD-write cache lines, unconditional stores force exclusive ownership (MESI M)
requests every cycle even when the written value has not changed, repeatedly invalidating
copies held by other writers/readers on other CCDs and contending with release/acquire
publication stores.

For statically selected stores, the pass rewrites:
```
*p = v;
```
into the value-equivalent form (with `freeze` on operands and a same-width aligned load):
```
if (*p != v) { *p = v; }
```
If the value is unchanged, the store is skipped and only a shared read is performed.
If it differs, the original store executes at its original program point.

The pass also relaxes `initializes` / `writeonly` parameter attributes and `memory` effects
on modified task functions and their direct callers so LLVM does not assume stores that
were skipped must always happen.

## What it does NOT do

- No offline training, no sampled execution traces, no PGO, no branch weights from runs.
- No module-name, workload, PC, or task-ID specialization.
- No change to task graphs, lane orders, scheduling windows, ticket/synchronization
  addresses or ordering, state bank layout, commit trace, DPI, or NEMU DiffTest.

## Inputs (purely static, environment variables)

| Variable | Meaning |
|---|---|
| `ASTRA_MODE` | Policy preset: `sparse` (writer CCDs >= 3 and stores/line in function <= 4) or `broad` (writer CCDs >= 2 and stores/line in function <= 8). `audit` is an optional instrumented diagnostic mode that counts identical vs different stores. |
| `ASTRA_LINES` | Path to a binary byte table, one byte per 64-byte line of `Model` (length `(sizeof(Model)+63)//64`). Byte `0` means not eligible. Otherwise: low nibble (`b & 0x0F`) = static writer CCD count; bit 4 (`b & 0x10`) = 1 if the line is in the variable/wire region rather than the state-bank region. Bytes are only nonzero for fully covered, initialized lines. |
| `ASTRA_BODIES` | Comma-separated symbol names of eligible task body functions in the translation unit. Functions must match the task body ABI `void(Model*)`. |

Only simple (non-volatile, non-atomic, address-space 0) integer stores of width
8/16/32/64 bits with a constant byte offset from the function's single pointer argument
are considered, and each candidate byte range must lie completely inside its 64-byte line
(no reading padding or neighboring fields).

## Building the plugin

Build with LLVM 23 (matching the compiler used for the model objects):

```sh
clang++-23 -I/usr/lib/llvm-23/include -std=c++17 -D_GNU_SOURCE -D_GLIBCXX_USE_CXX11_ABI=1 \
  -D__STDC_CONSTANT_MACROS -D__STDC_FORMAT_MACROS -D__STDC_LIMIT_MACROS -fno-exceptions \
  -O2 -fPIC -shared silent.cpp -o silent.so -L/usr/lib/llvm-23/lib -lLLVM-23
```

## Applying to task objects and linking

For each linked model task object whose bitcode source is available (for example `unit*.bc`
or `move*.bc`/`lowered*.bc` plus direct fork helpers), recompile that bitcode with the same
flags used for the original object plus `-fpass-plugin=<path>/silent.so`, setting
`ASTRA_MODE`, `ASTRA_LINES`, and `ASTRA_BODIES` per translation unit. Keep unmodified
objects and all runtime/dispatcher objects unchanged and relink normally.

Example environment for one translation unit:
```sh
export ASTRA_MODE=broad
export ASTRA_LINES=/path/to/lineclasses.bin
export ASTRA_BODIES='phase_body_12,phase_body_15,...'
clang++-23 -march=native -O3 -ffunction-sections -fpass-plugin=./silent.so \
  -c task_unit.bc -o task_unit.o
```

Run with the simulator's normal untrained multithreaded dense settings, for example:
`GSIM_THREADS=48 GSIM_MT_EXECUTOR=dense DIFFTEST_N=1 GSIM_DIFF_BATCH=0`, pinned to 48 physical cores.

## Validation and measured results (KMHv3 48-thread model, NEMU N=1 cycle-by-cycle DiffTest)

- CoreMark 100,000 cycles (`instrCnt=239848`, `cycleCnt=100000`, `pc=0x80000bca`):
  commit trace (116,029 records) identical to unmodified baseline, all NEMU checks pass.
  Across two independent 12-sample paired series, `broad` reduced wall time by ~10.1-10.3%
  vs the untrained `directMix` dispatcher baseline (median ~5.03s for 100k cycles, ~19.89 kHz,
  peaking at ~20.09 kHz vs ~17.92 kHz baseline). `sparse` reduced wall time by ~6.5%.
- MicroBench 100,000 cycles independent holdout (`instrCnt=134966`, `cycleCnt=100000`,
  `pc=0x80000308`, trace of 66,251 commits identical to baseline, never used for tuning):
  `broad` reduced wall time by +9.45% (6/6 paired rounds won, n=12 samples per arm);
  `sparse` reduced wall time by +6.33% (independently cross-checked at +6.18%, 12/12 pairs won).
- Diagnostic counters (`audit` mode only, excluded from timed binaries): 94.0% of guarded
  stores wrote an unchanged value.

## Optional vector / i128 extension (`VS_VEC=1`)

`silent.cpp` supports an additional pure-static type extension controlled by the `VS_VEC`
environment variable at compile time:

- `VS_VEC=0` (or unset): exact original behavior (only 8/16/32/64-bit scalar integer stores),
  reproducing the original `sparse` / `broad` site selection bit for bit.
- `VS_VEC=1` (`broad` + vector/i128 extension): in addition to the original scalar stores,
  also filters integer vector stores of total width <= 512 bits (multiple of 8 bits) and
  `i128` stores on the exact same selected lines, provided the store's byte range lies
  completely within one 64-byte cache line. Each store instruction counts as 1 site in the
  same `stores_per_line <= 8` density counter (the density counter is evaluated before type
  filtering, identical to `VS_VEC=0`), so the original scalar selection is an exact subset.

Implementation: vector store values are bitcast in LLVM IR to an equal-width scalar integer
(`iW`) for the `old != next` comparison and aligned load; the original vector store executes
unchanged whenever a difference exists. IR memory-effect and `writeonly`/`initializes`
relaxation and module verification are identical to the scalar pass.

Measured on KMHv3 48T (`taskset 128-143,152-183`, NEMU N=1, `DIFFTEST_N=1 GSIM_DIFF_BATCH=0`,
no offline training, no PGO): CoreMark 100k commit trace (116,029 records) and MicroBench
100k (66,251 records) and MicroBench GOOD TRAP (160,535 records) traces match baseline bit for bit.
In paired interleaved runs of `broad` (`VS_VEC=0`) vs `VS_VEC=1` on `broad` lines:
- Independent Astra series (8 pairs CoreMark, 6 pairs MicroBench): +1.86% wall reduction on
  CoreMark 100k (median ~4.99s, ~20.04 kHz) and +2.04% on MicroBench 100k.
- Independent second series (6 pairs CoreMark, ~20.4s per FIFO lock ticket): median 4.901s
  (~20.4 kHz) vs 5.027s baseline, 6/6 paired wins with median +2.01% wall reduction.
- PMU (100% counter running time): L2 change-to-X exclusive transitions drop ~10% on both
  CoreMark (-10.81%) and MicroBench (-9.99%) vs baseline.
