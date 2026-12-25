# GSIM-MT: guarded ready scheduling

GSIM compiles FIRRTL to a C++ simulator. The `ready` scheduler can issue a
later task while the queue head waits for another worker. Optional offline
specialization builds a second executable for the same model and host. It
uses observations to choose optimizations, **not** to decide whether a result
is correct. The original task remains available when an assumption fails.
Neither path batches `step()` calls or changes reference-check frequency.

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

The examples use the current generator's `heft` path by default. For a
separate comparison against the original `deliver/cptopdown-dirty-chunk`
generator, build that revision in a second checkout of this repository:

```bash
git worktree add --detach "$work/base" 378c66e08a8d1ff910ee0cb48af4db4382bfe9af
make -C "$work/base" -j4 build-gsim CXX=clang++
python3 tools/mt/benchmark.py --filter "$work/comparison" --workers 4 \
  --baseline-gsim "$work/base/build/gsim/gsim"
```

This comparison uses the same FIRRTL, driver, width, task target, window and
compiler flags. The generated graphs can differ. Use `optimized_over_native`
to isolate the fitted pipeline from the scheduler change. The optional
historical comparison requires a checkout containing the parent commit.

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

The optional pass substitutes stable whole-byte integer loads only after
excluding overlapping stores. At runtime a worker must acquire its inputs
and validate the exact assumptions against the model. Shared register checks
run at publication; other checks run at the reader or follow a proven scalar
producer. A fallback publishes the actual result, not a predicted value.
Whole-task reuse checks the live read set **and** the existing destinations.
Pure value caches compare complete keys. Wide integer slices restore their
payloads; AVX-512-specific paths are selected at compile time. External calls
and deferred diagnostics keep their ordering edges. The native controller
still performs reset handling, joins, replay and event flushing.

Placement uses the shared-L3 groups of the allowed CPUs. For timing, reserve
one physical core per worker, exclude SMT siblings and keep the same CPU and
memory placement throughout. On systems permitting affinity changes set
`GSIM_MT_CPU_AFFINITY=auto` before calibration and execution. Build and run on
the same CPU architecture (`-march=native`). Repeat independent alternating
pairs and report regressions and A/A noise; don't add separate gains.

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
packed comparisons with overlapping producers, and inputs that change after
sampling. The optional pipeline does not require changes to another repository.
For a processor run, supply your own matching FIRRTL, model host, application,
reference machine and build flags. Keep reference checking enabled every step.
Record the input revisions, retired instructions, cycle count, exit reason,
CPU placement, compiler flags and whether calibration is included. A result
from a different host or an unpublished processor model is not a measurement
of this checkout.
