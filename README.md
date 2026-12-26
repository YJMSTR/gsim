# GSIM-MT: guarded ready scheduling

GSIM compiles FIRRTL to a C++ simulator. The `ready` scheduler can issue a
later task while the queue head waits for another worker. Optional offline
specialization builds a second executable for the same model and host. It
uses observations to choose optimizations, **not** to decide whether a result
is correct. The original task remains available when an assumption fails.
Neither path batches `step()` calls or changes reference-check frequency.

## Quick start: choose a build

Run these Bash commands from the repository root on Linux x86-64. The
included memory example needs no external RTL, image or reference machine.

### Direct ready: no training

Install GNU Make, Flex, Bison, GMP development headers and Clang 19 or
newer. This path does not need the LLVM development tools, a profile or
a calibration run. Set the worker count **before** generating the model.

```bash
set -euo pipefail
export GSIM_THREADS=4 GSIM_MT_EXECUTOR=dense
unset GSIM_MT_COST_OVERRIDE GSIM_MT_BUBBLE_PROFILE GSIM_MT_DENSE_TRIAL
make -j4 build-gsim CXX=clang++
work=$(mktemp -d)
mkdir "$work/model"
build/gsim/gsim --mt-mode=on --mt-scheduler=ready --mt-target-tasks=64 \
  --mt-lookahead-window=16 --dir "$work/model" test/mt-memory-commit.fir
clang++ -std=c++17 -O3 -march=native -pthread -fbracket-depth=2048 \
  -Wno-parentheses-equality -I "$work/model" "$work/model/"*.cpp \
  test/mt-memory-commit.cpp -o "$work/emu"
"$work/emu"
```

Expect `65481b27f51b3e1a` after 10,000 steps. Stop here to run without
training. To change the width, generate into a new directory and rebuild.

### Optional: train and run the fitted model

Keep the same shell and generated model. Add Python 3.10+, GNU binutils,
Clang 23 and matching LLVM 23 development files. The driver below takes no
arguments, so the builder runs it once for sampling without `--train`.
It also runs timing probes to choose placement.

```bash
make -j4 build-mt-tools CXX=clang++-23 LLVM_CONFIG=llvm-config-23
python3 tools/mt/build.py --model "$work/model" --out "$work/pair" \
  --start 0 --samples 128 --window 16 -j 4 -- test/mt-memory-commit.cpp
"$work/pair/native"
"$work/pair/optimized"
```

Both must print the same checksum as `emu`. `native` is the unfitted
control produced **during** training; use `emu` above to skip training
entirely. Run `optimized` again without rebuilding to reuse the fitted
plan. For your own model, replace the FIRRTL and driver in both steps.
Pass one `--train "driver arguments"` per calibration workload before
`--`, then pass the actual workload arguments to the executable at run
time. Use a fresh `--out` directory for each fit.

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

**Use the direct ready build for this workload.** On a single-core KMHv3
model, offline fitting reduced throughput in all six comparisons. The
two-iteration CoreMark image was still running at the cycle limit. These
are simulation rates, not CoreMark scores. Earlier results near 26 kHz
used a different integration and did not reproduce in this comparison.

| Build | GSIM feedback | kHz, first / repeat | Process seconds, first / repeat | A/A gap |
| --- | --- | ---: | ---: | ---: |
| Direct ready (`emu`) | None | 15.098 / 15.023 | 6.6236 / 6.6564 | 0.38% |
| Ready control (`native`) | None | 14.892 / 14.952 | 6.7151 / 6.6881 | 0.85% |
| Fitted (`optimized`) | Offline GSIM profile | 14.165 / 14.179 | 7.0596 / 7.0525 | 0.08% |

All three used one model generated by GSIM `f7d9ba08` and the same 51 host
objects from [DiffTest `bcf3f097`](https://github.com/YJMSTR/difftest/commit/bcf3f0976f079a9d845d4e15313dfd3c35d6f7fd).
The optional tools used the wide schedule reader from `e5e5b514` and
the unsigned transfer fix in this revision. Neither changes the generator.
The direct build does not run the trainer. `native` shares the fitted
build's raw LLVM objects but uses no fitted decisions. Compiler PGO and
BOLT were off throughout. The fitted build sampled both CoreMark and
MicroBench; CoreMark is **not** a held-out workload.

- AMD EPYC 9654, 48 physical cores in six shared-L3 groups on one NUMA
  node, local memory. Clang 24 generator, Clang/LLVM 23 model and host.
- After two consecutive A/A processes per build, run three alternating
  rounds of `emu`, `native`, `optimized`, reversing order each round.
  Repeat with the opposite starting order. Each rate is `100 / median(s)`,
  including startup, 100 reset cycles, 100,000 guest cycles, four drain
  cycles and shutdown. A/A is the longer time divided by the shorter, minus
  one. Median paired throughput fell 6.24% / 5.70% versus direct ready.
- NEMU remained enabled. Separate diagnostic links matched a same-graph
  FIFO control across 100,004 post-reset state and ordered-event frames,
  30 event types, 100,003 enabled step callbacks and 54,992 reference
  comparisons. Require cycle-limit termination, 239,848 retired
  instructions and PC `0x80000bca` on the measured image.
- Build and calibration are outside the process clock. The direct build
  took 222.12 s after generation (10 jobs). The optional build used the
  existing host objects and took 637.57 s including two sampling runs and
  eight placement probes. That job paused for resource contention; its
  elapsed time is not a clean build-speed comparison. No timed simulation
  included a pause.

#### Processor: direct build without training

The RTL, matching generated host interfaces, application images and NEMU
are external inputs. The FIR filter below needs none of them. For the
processor run, set `NOOP_HOME` to the design root, `RTL_DIR` to the directory
containing `SimTop.fir`, `DT` to the companion DiffTest checkout, `NEMU_HOME`
to the reference directory, and `nemu`, `coremark` and `microbench` to
the corresponding files. Use absolute paths without spaces. Allow enough
memory for generation (about 150 GiB peak RSS for this input). Pin both
simulators to the same physical cores and local memory during calibration
and timing (here `numactl --physcpubind=128-143,152-183 --membind=1 bash`).
The direct model and optional tools were compiled with 10 and 4 jobs,
respectively. Run from the GSIM checkout:

```bash
set -euo pipefail
unset GSIM_MT_COST_OVERRIDE GSIM_PROFILE_DIR GSIM_SAMPLE_START GSIM_SAMPLE_COUNT
unset GSIM_MT_BUBBLE_PROFILE GSIM_MT_DENSE_TRIAL GSIM_PGO_CFLAGS
export GSIM_THREADS=48 GSIM_MT_EXECUTOR=dense GSIM_MT_CPU_AFFINITY=auto
export DIFFTEST_N=1 GSIM_DIFF_BATCH=0
work=$(mktemp -d)
sim=$work/gsim-compile
mkdir -p "$sim/model"
make -j8 build-gsim CXX=clang++
GSIM_MT_CONE_ACTIVITY=1 build/gsim/gsim --mt-mode=on --mt-scheduler=ready \
  --mt-target-tasks=4800 --mt-lookahead-window=16 --cpp-max-size-KB=4096 \
  --sep-mod=__DOT__ --sep-aggr=__DOT__ --dir "$sim/model" "$RTL_DIR/SimTop.fir"
make -C "$DT" -j10 gsim-build-emu NOOP_HOME="$NOOP_HOME" BUILD_DIR="$work" \
  RTL_DIR="$RTL_DIR" GEN_CSRC_DIR="$NOOP_HOME/build/generated-src" \
  NUM_CORES=1 NEMU_HOME="$NEMU_HOME" REF=Nemu NO_DIFF=0 EMU_THREADS=48 \
  WITH_CHISELDB=0 WITH_CONSTANTIN=0 WITH_SPIKE_DASM=1 OBJCACHE= \
  MMA_BACKEND=cpu MMA_BATCH_SIZE=64 MMA_BACKPRESSURE_FACTOR=4 \
  GSIM_CXX=clang++-23 PGO_WORKLOAD= PGO_CFLAGS= PGO_LDFLAGS= PGO_BOLT=0 LLVM_BOLT= \
  EMU_OPTIMIZE='-O3 -march=znver4 -DCPU_XIANGSHAN -DGSIM_MT_DENSE_OWNER_READY_FLAGS_COMPILE=1'
run_cm() {
  python3 - "$1" -i "$coremark" --diff "$nemu" -b 0 -e 0 -C 100000 <<'PY'
import subprocess, sys, time
start = time.monotonic_ns()
subprocess.run(sys.argv[1:], check=True, stdin=subprocess.DEVNULL)
print(f"{sys.argv[1]}: {(time.monotonic_ns() - start) / 1e9:.6f} seconds")
PY
}
run_cm "$sim/emu"
```

Stop here for a completely untrained run.

#### Processor: offline training and paired comparison

For the optional comparison,
keep the same shell, model, CPU set and host objects. Each `--train` run
starts from reset. The sampling window starts at step 15,587 and spans 513
steps. Build into a fresh directory; placement may differ across builds.

```bash
make -j4 build-mt-tools CXX=clang++-23 LLVM_CONFIG=llvm-config-23
python3 tools/mt/build.py --model "$sim/model" --out "$work/pair" \
  --start 15587 --samples 513 --window 16 -j 10 \
  --train "-i $coremark --diff $nemu -b 0 -e 0 -C 20000" \
  --train "-i $microbench --diff $nemu -b 0 -e 0 -C 20000" \
  -- "$sim/other/"*.o -lz -lzstd -ldl
direct=$sim/emu control=$work/pair/native fitted=$work/pair/optimized
for exe in "$direct" "$control" "$fitted"; do run_cm "$exe"; run_cm "$exe"; done
for first in 0 1; do
  for round in 0 1 2; do
    if (( (first + round) % 2 )); then
      run_cm "$fitted"; run_cm "$control"; run_cm "$direct"
    else
      run_cm "$direct"; run_cm "$control"; run_cm "$fitted"
    fi
  done
done
```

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
