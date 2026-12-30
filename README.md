# GSIM-MT: Mega, 48-worker KMHv3 backend

Mega overlaps adjacent simulator steps without advancing the host or the
reference model. It is a fixed integration for **one guest core**, not a
new default executor. The base generator is `f7d9ba08`; its general-purpose
[ready scheduler](#guarded-ready-scheduling) remains available separately.

## Mega: what runs concurrently

- Lane zero runs on the host thread. The other 47 workers may start a bank
  update as soon as its conflicting operations from the previous step have
  retired. A generation number and a bitmap record actual completions, not
  just the position of a moving queue head.
- `tools/mt/mega/cut.py` intersects byte ranges for updates, logic, probes
  and host ports. Of 506 candidate roots, 205 may run ahead. Three need
  direct completion credits for previous writes not ordered by an update.
  The host still controls port access, event delivery and reference steps.
- Task compilation packs compatible integer operations into SIMD lanes, then
  compares eligible stores against the current destination. Runtime reuse
  requires exact masked input equality. A feedback change or a deferred
  event invalidates the snapshot. No workload profile or PGO is required.

## Build Mega

Linux x86-64, Python 3.10+, Clang/LLVM 23 including development headers,
GNU binutils, zlib and zstd are required. The reference build uses native
code generation on AMD EPYC 9654 with AVX-512BW. Run from the repository root.
The following checks and LLVM plugin build do not need a processor model:

```sh
python3 test/test_mt_mega.py
work=$(mktemp -d)
python3 tools/mt/mega/build.py --plugins-only --out "$work/plugins"
```

**Processor inputs are external.** The repository contains the backend,
not the generated KMHv3 design, host objects, workload or NEMU. A plain
`--mt-scheduler=ready` model is not a substitute. Set `MEGA_INPUTS` to the
matching build bundle. Its `manifest.json` binds the generated headers and
lane orders, byte footprints, bank layout, task bitcode, symbol map, line
classes, host objects and ordered link groups to this one integration.
The builder checks the manifest before interpreting any paths. It verifies
each input used, regenerates the cut and bank tables, and compiles the
runtime from source. Missing task objects are rebuilt from bitcode. Add
`--rebuild` to recompile all 1,555 task units, including those without
eligible stores.

```sh
python3 tools/mt/mega/build.py --inputs "$MEGA_INPUTS" --out "$work/build" -j 4 --observer
```

The builder rejects a different cut, task object, runtime or linked image.
Compiler, CPU target and linker changes can affect byte identity. The SHA-256
of `mega` is `9195f0fa245f32b3b8b492e3b6e7309a9269fa734b2cc6c342aea91c5159407f`.
`observer` is a separate executable that records frames and forwards every
original DiffTest call. Never use it for timing.

## Run the single-core processor

Use a fresh working directory for each process. Set `CORES` to 48 distinct
physical cores on one NUMA node and `INPUTS` to an absolute path containing
the two-iteration image and the reference library. The host uses a single
DiffTest slot, a single reset sequence before receiver construction, and
no reset after admitting cross-step work.

```sh
export GSIM_THREADS=48 GSIM_MT_EXECUTOR=dense GSIM_MT_CPU_AFFINITY=auto
export DIFFTEST_N=1 GSIM_DIFF_BATCH=0 NEMU_HOME="$INPUTS"
mkdir "$work/run"
(cd "$work/run" && taskset -c "$CORES" "$work/build/mega" \
  -i "$INPUTS/coremark-2-iteration.bin" --diff "$INPUTS/riscv64-nemu-interpreter-so" \
  -s 0 -b 0 -e 0 -C 100000)
```

Require DiffTest enabled, cycle-limit termination at PC `0x80000bca`,
239,848 retired instructions and `cycleCnt=100000`. For a separate check,
run `observer` with the same arguments in a new directory. Expect one
zero-step and 100,002 one-step calls. `frames.bin` contains each step byte
followed by 3,944 state bytes, with SHA-256
`f538d8e81195211215eb434cd32c599b99cb229882742142cc5fd878f2584a22`.

The reference image took a median **4.711377 s (21.225 kHz)** over six
fresh processes on the host above. This includes loading, reset, DiffTest
and shutdown. It is a simulation rate for a fixed window, not a completed
CoreMark score. The older measurements below used different builds.

## Guarded ready scheduling

GSIM compiles FIRRTL to a C++ simulator. The `ready` scheduler can issue a
later task while the queue head waits for another worker. Optional offline
specialization builds a second executable for the same model and host. It
uses observations to choose optimizations, **not** to decide whether a result
is correct. The original task remains available when an assumption fails.
Neither path batches `step()` calls or changes reference-check frequency.

## Representative performance

On the included FIR filter, **ready scheduling alone was fastest at four
workers**. At 16 workers, the fitted build delivered **1.535x and 1.498x**
the throughput of the original HEFT build at the same width. Four workers
still gave higher absolute throughput on this small model. These are
simulator steps per second for the included examples, not processor scores.

Each cell shows **first run / repeat** on the same binaries. `heft` uses the
parent generator (`378c66e0`, dirty-chunk commit). `native` uses the ready
scheduler from `744442e1`; `optimized` adds specialization and placement.
The table records that revision, not a new measurement of later changes.
To reproduce the original comparison, run the commands in a checkout of
`744442e1`. Running them at the current revision measures the current tools.

| Example | Workers | HEFT (kHz) | Native (kHz) | Optimized (kHz) | Native vs HEFT | Optimized vs HEFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FIR filter | 4 | 574.2 / 568.5 | 772.7 / 777.1 | 756.8 / 753.2 | 1.347x / 1.377x | 1.317x / 1.298x |
| FIR filter | 16 | 370.1 / 371.9 | 541.2 / 536.2 | 563.7 / 559.4 | 1.477x / 1.449x | 1.535x / 1.498x |
| Memory commit | 4 | 591.9 / 583.6 | 812.3 / 833.6 | 723.0 / 738.5 | 1.376x / 1.428x | 1.204x / 1.252x |

The largest A/A differences across the three builds were 2.0% / 1.4%,
3.4% / 6.8% and 8.7% / 4.1%, respectively. The extra gain from fitting
at 16 workers (7.0% / 5.6% over `native`) did not consistently exceed this
noise. On memory commit, fitting **reduced** throughput by about 10% versus
`native`. Measure both paths before choosing one.

[Reproduce the table](#reproduce-the-table) or start with the small example below.

### Processor workload: 100,000 cycles from reset

A separate integration of guarded scheduling, specialization, task reuse
and the optimized issue queue callback reached **25.996 kHz** on a
**single-core KMHv3** model, with **25.965 kHz** on independent repeat.
Whole-process times were 3.8468 s and 3.8514 s. The two-iteration CoreMark
image was still running when the host stopped at the cycle limit
(PC `0x80000bca`). These are simulation rates, not CoreMark scores.

- AMD EPYC 9654, 48 workers on separate physical cores in six shared-L3
  groups on one NUMA node, local memory. Clang/LLVM 23, native code generation.
- Two fresh processes per measurement, interleaved with other builds.
  The repeat reversed the starting order. Each rate is
  `100000 / median(process wall seconds) / 1000`. The clock covers startup,
  100 reset cycles, the measured cycles, four drain cycles and shutdown,
  not compilation or calibration.
- NEMU remained enabled (`DIFFTEST_N=1`, `GSIM_DIFF_BATCH=0`).
  All 54,992 packets were checked. The DUT retired 239,848 instructions.
  Separate instrumented runs matched 100,004 state and ordered-event frames
  and 100,003 enabled reference-step callbacks.

**Reproduction boundary:** this processor run predates the standalone
integration here. It used a separately generated model and linked host;
the table is not a measurement of a clean checkout. The RTL, application
and NEMU are not bundled. With a matching host, use the model build below
and the same inputs for both executables. For a host with the corresponding
cycle-limit interface, run each fresh process as follows:

```bash
export GSIM_THREADS=48 GSIM_MT_EXECUTOR=dense GSIM_MT_CPU_AFFINITY=auto
export DIFFTEST_N=1 GSIM_DIFF_BATCH=0
/usr/bin/time -f '%e seconds' "$simulator" -i "$coremark" --diff "$nemu" -b 0 -e 0 -C 100000
```

Require cycle-limit termination, equal retired counts and complete reference
checks before comparing times. For a self-contained 100,000-step comparison
use the FIR filter below.

## Build and run a comparison

On Linux x86-64, install GNU Make, GNU binutils, Flex, Bison, GMP development
headers, Python 3.10 or newer and Clang. The generator needs Clang 19 or
newer. The optional bitcode tools require matching Clang and LLVM 23
development files, including `llvm-config-23`. Run from the repository root:

```bash
make -j4 build-gsim CXX=clang++
make -j4 build-mt-tools CXX=clang++-23 LLVM_CONFIG=llvm-config-23
work=$(mktemp -d)
python3 tools/mt/benchmark.py --example "$work/example" --workers 4
```

This uses only the included `test/mt-memory-commit.fir` and its host. Each
process executes 10,000 steps. The expected checksum is `65481b27f51b3e1a`.
The command compares three builds: `heft` with dirty-chunk commit, `native`
with the ready scheduler, and `optimized` with specialization and placement.
It checks stdout, then reports A/A variation, alternating process times,
median paired speedups and rates in kHz. `build_seconds` covers calibration
and building the ready pair, not the separate HEFT build.
A ratio below one is a slowdown. This small example exercises the build and
memory-commit paths; process startup and synchronization can dominate it.
It is not a processor benchmark. No submodule, network connection, previously
generated model or external reference machine is needed for the example.

The executables and fitted plan remain in `"$work/example/pair"`.
Repeat the measurement without recompiling:

```bash
python3 tools/mt/benchmark.py --pair "$work/example/pair" --cycles 10000 --repeats 4
```

For a larger arithmetic workload, use the included programmable FIR filter
bank. It accepts one sample per cycle across 16 channels, computes 96 taps
per channel, changes coefficients halfway through and resets again at step
75,000. The example compares a rolling checksum at **every** step before
timing 100,000-step processes without tracing. It samples 512 steps after
the first 2,048. The second coefficient set is unseen during calibration.

```bash
python3 tools/mt/benchmark.py --filter "$work/filter" --workers 4
python3 tools/mt/benchmark.py --pair "$work/filter/pair" --cycles 100000
```

## Reproduce the table

The quick examples above use the current generator for all three builds.
The table instead uses `--baseline-gsim` to run the original generator from
`deliver/cptopdown-dirty-chunk`. Use a checkout containing the parent commit.
No other repository or workload files are needed.

Measured on Linux x86-64, AMD EPYC 9654, with 16 physical cores in one NUMA
node (two shared-L3 groups, no SMT siblings in the CPU set). Both worker
counts used the same CPU set, local memory and no per-thread pinning.
The generator used Clang 24; model compilation and the tools used Clang/LLVM
23 with native CPU code generation. For equivalent placement, choose cores
with `lscpu -e=CPU,CORE,NODE,CACHE` and start a shell with `numactl` before
building. For example, `numactl --physcpubind=168-183 --membind=1 bash` on
the measured host. Adjust the CPU and node IDs for your machine.

Run this Bash block from the repository root. Each `--pair` run reuses the
preceding binaries and reads the worker count from their plan.

```bash
set -e
unset GSIM_MT_CPU_AFFINITY GSIM_SAMPLE_START GSIM_SAMPLE_COUNT
work=$(mktemp -d)
git worktree add --detach "$work/base" 378c66e08a8d1ff910ee0cb48af4db4382bfe9af
make -C "$work/base" -j8 build-gsim CXX=clang++
make -j8 build-gsim CXX=clang++
make -j4 build-mt-tools CXX=clang++-23 LLVM_CONFIG=llvm-config-23

compare() {
  local dir="$work/$1" example=$2 workers=$3 steps=$4
  python3 tools/mt/benchmark.py "$example" "$dir" --workers "$workers" \
    --baseline-gsim "$work/base/build/gsim/gsim" --repeats 4 > "$dir.json"
  python3 tools/mt/benchmark.py --pair "$dir/pair" --cycles "$steps" \
    --repeats 4 > "$dir-repeat.json"
}
compare fir4 --filter 4 100000
compare fir16 --filter 16 100000
compare memory4 --example 4 10000
printf 'Results: %s\n' "$work"/*.json
```

Check `output` in both JSON reports: `750210ad0c5de45d` for the FIR filter
and `65481b27f51b3e1a` for memory commit. Each report includes two back-to-back
runs per build for `aa`, then four rounds alternating forward and reverse
order. `khz` is steps divided by median whole-process seconds and 1,000.
`paired_speedup` is the median of the within-round time ratios, **not** the
ratio of the displayed rates. All builds use the same input, host, worker
count, task target (64), window (16) and model compiler flags. The generated
graphs can differ.

Timing includes process startup and teardown, not compilation, calibration
or the FIR trace comparison. `build_seconds` for the ready pair was 9.27 s
(FIR, 4 workers), 9.32 s (FIR, 16) and 4.73 s (memory, 4). To remove just
the baseline checkout after measurement, run `git worktree remove "$work/base"`.

## Use your own FIRRTL and host

Start in a fresh output directory. The following commands are executable as
written with the included driver. Replace the input and host together.

```bash
export GSIM_THREADS=4 GSIM_MT_EXECUTOR=dense GSIM_MT_CONE_ACTIVITY=1
work=$(mktemp -d)
mkdir "$work/model"
build/gsim/gsim --mt-mode=on --mt-scheduler=ready \
  --mt-target-tasks=64 --mt-lookahead-window=16 \
  --dir "$work/model" test/mt-memory-commit.fir
```

**Ready scheduling only.** This path does not require LLVM development files.

```bash
clang++ -std=c++17 -O3 -pthread -Wno-parentheses-equality -I"$work/model" \
  "$work/model"/*.cpp test/mt-memory-commit.cpp -o "$work/ready"
"$work/ready"
```

**Profile and specialize.** Use the same host sources, extra objects and link
flags after `--`. Pass additional model compiler options as `--cxxflag=-I...`.
Use a new output directory for each build. Keep it private: fitted constants
and intermediate files may contain model and input data.

```bash
python3 tools/mt/build.py --model "$work/model" --out "$work/pair" \
  --samples 128 --window 16 -j 4 -- test/mt-memory-commit.cpp
"$work/pair/native"
"$work/pair/optimized"
```

- `GSIM_THREADS` includes the calling thread. Use the same width when
  generating, calibrating and running. The optional pipeline uses up to 64
  workers and windows 1 through 64. `--threads` controls FIRRTL parsing.
- Training runs the host repeatedly, with a fresh process and a single model
  per run. Use a deterministic host that destroys its model on exit and can
  safely run repeatedly. For each `--train 'arguments for one run'` the host
  must execute at least `--start` plus `--samples` steps. With no `--train`,
  the host receives no arguments. No stimulus sequence is replayed at runtime.
- The build measures original task times and runs two opposite-order pairs
  with and without eligible local guards. It keeps the original body only
  when it saves at least 20 ns and 20% in both orders on every supplied run.
  `plan.json` records the resulting lanes, worker CPUs and calibration/build
  time. Separate builds may pick different placements.
- Use `--check` in a separate build directory for guard, cache-hit, transfer
  and predicate diagnostics. Do not time this build. Compare the complete
  per-step outputs, ordered callbacks and termination condition against the
  native host on both calibration and unseen inputs before measuring.
- `benchmark.py --pair` requires a fixed-length driver with nonempty,
  deterministic stdout. Pass the actual number of steps as `--cycles` and
  any driver arguments after `--`. Do not use a cycle limit as the step count
  if the application can exit early. For a host with variable log messages,
  use its own architectural checker and measure process wall time instead.

## Scheduling and correctness

The default scheduler remains `heft`. `ready` shares one release among a
producer's consumers and waits on the required state publishers. Up to 64
workers, state dependencies use a bit mask; larger teams retain the full
state barrier. A lookahead window of zero disables early issue. For windows
1 to 64 a sliding bitmap tracks completed positions. If no later task is
ready, the worker polls the missing publication for at most eight pauses,
then retries the head. A relaxed poll never authorizes execution. An idle
worker can prefetch register destination addresses without reading values.

The optional pass excludes loads that overlap stores, then selects stable
whole-byte inputs that feed reachable effects, addresses or control. It
leaves unselected loads in the IR, so any that survive optimization still
read live data. In chains of enabled writes it can move a calculation into
the branch that alone uses it. This requires disjoint reads and writes;
stores retain their original priority.

Workers acquire their inputs before validating assumptions. Register
publishers split all-zero predictions from other patterns. On fallback, a
producer compares its actual outputs, grouping dense checks by cache line.
Only subscribed bytes are read, and only readers of changed bytes have
their specialization rejected. Sparse checks remain scalar.

Whole-task reuse checks the live read set **and** the existing destinations.
If the sets overlap, a fill is valid only if those bytes were unchanged
across the evaluation. For tasks with deferred assertions, the cache can
only remember a path that emitted no event. Changes to its inputs force
re-evaluation. Other external effects cannot be cached. Pure value caches
compare complete keys. Wide integer slices restore their payloads;
AVX-512-specific paths are selected at compile time. The native controller
still handles reset, joins, replay and ordered event flushing.

Placement uses the shared-L3 groups of the allowed CPUs. For timing, reserve
one physical core per worker, exclude SMT siblings and keep the same CPU and
memory placement throughout. On systems permitting affinity changes set
`GSIM_MT_CPU_AFFINITY=auto` before calibration and execution. Build and run on
the same CPU architecture (`-march=native`). Repeat independent alternating
pairs and report regressions and A/A noise; don't add separate gains.

## Optional DiffTest integration

For a host using the topdown issue queue plugin, the companion
[DiffTest branch](https://github.com/YJMSTR/difftest/tree/opt/topdown-iq-bitset)
ranks only ready, valid, unissued entries. This is a host optimization,
not a scheduler option. The included examples do not use it.

Use that checkout when building the host, or compile its
`src/test/csrc/plugin/topdown/topdown_iq_info.cpp` with the host flags
and replace the previous object. Link exactly one implementation into
both members of the pair. Keep `DIFFTEST_N=1` and `GSIM_DIFF_BATCH=0`
during validation and timing. Run the standalone callback comparison
in the companion README before measuring the complete simulator.

## Standalone predicate lowering

`make build-mt-predicates CXX=clang++-23 LLVM_CONFIG=llvm-config-23` builds
just the comparison tool. For one Clang 23 bitcode module:

```bash
build/gsim/mt-predicates input.bc -o output.bc
```

The pass lowers packed equality tests in generated tasks and specialized
bodies. A required one is assigned to an OR operand only if the other cannot
supply it. An ambiguous subtree retains its masked test. For diagnostics,
`--check=observe` calls a user-supplied `extern "C" void observe(unsigned site,
unsigned original, unsigned lowered)` at each selected site. Site IDs are
module-local. Use a thread-safe observer that stops on the first mismatch.

## Verification and measurement limits

```bash
python3 test/test_mt_state_tasks.py
python3 test/test_mt_predicates.py
python3 test/test_mt_specialization.py
```

The tests cover per-cycle traces, reset and pending writes, window boundaries,
packed comparisons with overlapping producers, conditional writes, guard
projection and inputs that change after sampling. The optional pipeline
does not require changes to another repository.
For a processor run, supply your own matching FIRRTL, model host, application,
reference machine and build flags. Keep reference checking enabled every step.
Record the input revisions, retired instructions, cycle count, exit reason,
CPU placement, compiler flags and whether calibration is included. A result
from a different host or an unpublished processor model is not a measurement
of this checkout.
