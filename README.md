# GSIM-MT: single-cycle ready scheduling

`--mt-scheduler=ready` builds a schedule from the FIRRTL being compiled. It works
in the dense multithreaded backend; `heft` remains the default. Neither a previous
simulator nor a workload, profiling run, training window or per-design schedule
is an input to `ready`. The generated model still finishes one complete step
before returning to its caller. This option does **not** fuse cycles, batch
DiffTest, change the number of NEMU comparisons or replace the harness.

## Try it on the included memory design

Run at the repository root on Linux x86-64 with GNU make, Flex, Bison, GMP
development headers and Clang 19+ with C++17 and `_BitInt` support. This example
uses four available cores and needs neither a submodule nor a RISC-V toolchain.

```bash
make build-gsim CXX=clang++ -j4
export GSIM_THREADS=4 GSIM_MT_EXECUTOR=dense GSIM_MT_CPU_AFFINITY=auto
OUT=$(mktemp -d)
build/gsim/gsim --mt-mode=on --mt-scheduler=ready \
  --mt-target-tasks=64 --mt-lookahead-window=12 \
  --dir "$OUT" test/mt-memory-commit.fir
clang++ -std=c++17 -O1 -Wno-parentheses-equality -pthread -I"$OUT" \
  "$OUT"/*.cpp test/mt-memory-commit.cpp -o "$OUT/emu"
"$OUT/emu"
```

Check the generator's **`scheduler=ready`** line, worker count, state barrier,
publisher and remote-wait counts. The example prints a checksum over 10,000
steps. For the differential tests (Python 3 and `clang++`):

```bash
python3 test/test_mt_state_tasks.py
```

## Use it on another design

- Replace the input with a FIRRTL design supported by GSIM-MT. Build its
  generated `.cpp` files with **its own** driver and external module definitions.
  Keep the same input, compiler flags, driver, thread affinity and workload
  when comparing `--mt-scheduler=heft` and `--mt-scheduler=ready`. Generate each
  in a fresh directory. Compare the outputs before comparing elapsed time.
- `GSIM_THREADS` includes the calling worker. Set it **before generation**
  and to the same value at runtime. Regenerate and recompile when changing
  worker count, scheduler, partitioning or window. Changing only the workload
  needs no regeneration. `--threads` controls the parser, not the simulator.
- Select `GSIM_MT_EXECUTOR=dense` at runtime. Optional `GSIM_MT_CPU_AFFINITY=auto`
  pins workers within the process's allowed CPU set. Allow at least one
  physical core per worker. Use `--mt-lookahead-stats=on` at generation to
  diagnose stalls; leave it off for timings.
- `--mt-target-tasks` is a partitioning target, not a required count.
  `--mt-lookahead-window=0` keeps fixed worker order (default). A positive
  window permits independent tasks to pass a blocked task. Windows 1–64 use
  a moving completion mask; larger windows use explicit predecessor lists.
  Chains can exceed 64 tasks in either case.
- Each remote producer publishes once to all consumers. Up to 64 workers,
  compute tasks wait on relevant state updates, including reads **and** writes
  of prior-cycle storage. Opaque effects wait conservatively. Above 64 workers
  the state phase retains its all-worker barrier. Both paths retain the final
  join, reset handling and pending memory commits.

This is a scheduling choice, not a guarantee of speedup. Dependency depth,
task size and synchronization costs vary with the circuit and input activity.
The post-link experiment at `68d36ccd48` required a frozen model. Its results
are **not** measurements of this native generator.

## Optional: re-place a ready model and forward next-cycle work

`scripts/flow/flow.py` consumes an **unmodified generated model directory**
from `ready` (2–64 workers, native lookahead 1–64). It needs Python 3.10+.
Use a new output directory and recompile **all** objects including the driver:
both the release slots and field layout can change. Nothing changes for plain
`--mt-scheduler=ready`.

Continuing the included memory example, collect one task-cost profile, then
build and run a second binary. Keep profiling off during timing.

```bash
GSIM_MT_BUBBLE_PROFILE=1 GSIM_MT_BUBBLE_TASKTIMES="$OUT/cost.csv" "$OUT/emu"
python3 scripts/flow/flow.py "$OUT" "$OUT-flow" --profile "$OUT/cost.csv" \
  --cluster 1 --window 16 --carry 256
clang++ -std=c++17 -O1 -Wno-parentheses-equality -pthread -I"$OUT-flow" \
  "$OUT-flow"/*.cpp test/mt-memory-commit.cpp -o "$OUT-flow/emu"
"$OUT-flow/emu"
```

- Omit `--profile` for static costs. A profile must come from the **same
  original task graph**, not necessarily the same workload. `--cluster`
  is the number of consecutive workers sharing a cache (1 if unknown).
  `--window` controls independent work issued past a blocked task (1–63).
- On a small shared cache try `--stream --prefetch 5`. `--stream` emits
  **whole task definitions** in the new worker order, leaving each task's
  statements intact. `--prefetch N` hints the first 4 KiB of code N positions
  ahead on the same worker (x86-64 ELF, 1–63). It does not run that task or
  read simulated state. Both options are off by default: compare on the same
  CPU set and NUMA node, since prefetch can waste bandwidth on larger hosts.
- `--selects` can shrink long runs of clear-priority array writes. It only
  matches constant indices, constant clear/set results and initialized unsigned
  scalar conditions and fallback values. The mask keeps the full fallback
  value, not just its low bit. `stats.selects` counts transformed stores.
- Placement retains original compute dependencies, local wait masks, distant
  local predecessors, state credits and ordered external calls. Consecutive
  black boxes can be placed together with `--calls runs` to avoid inter-core
  handoffs. This never skips a call. Opt in only if the implementations are
  independent of worker identity, thread-local state and deferred logging;
  the default `--calls keep` preserves the original callback workers.
  Only the generated port and step interfaces are supported; do not depend
  on addresses of internal fields. `--no-pack` keeps their original order.
- Without `--carry`, this is a within-cycle scheduler. A positive value
  requests next-cycle forwarding for pure register-fed roots above that
  estimated cost (ns with a profile). Placement of current-cycle tasks is
  unchanged. Each forwarded root uses a tail slot on its own worker. Once
  this cycle's readers and next-state writers finish, the slot can evaluate
  from D before the join, including during a lookahead opportunity. The next step
  rechecks every Q input and falls back to normal evaluation on any mismatch.
  Exposed ports, RAM updates, callbacks and host feedback stay at their normal
  boundaries. A live asynchronous replay path disables forwarding. For
  `RANDOMIZE_INIT`, use `--no-pack` and omit `--carry`.
- Check `flow.json` for the actual schedule and `stats.temporal.count` for
  selected roots (possibly zero). Compile with `-DGSIM_MT_CARRY_DIAG` for
  execution counts, not for timing. The schedule needs no change to DiffTest;
  the temporal window is independent of reference comparison frequency.
  Check correctness on your workloads before measuring. The added waits,
  layout changes and input checks are not profitable on every model.

`python3 test/test_mt_flow.py` exercises the transform and generated models.

<details>
<summary>Historical XiangShan HEFT reference (not the ready scheduler)</summary>

The following recipe and measurements describe the earlier **cptopdown +
dirty-chunk** configuration. Its specific RTL, DiffTest branch, workloads and
paths are not dependencies of the native `ready` option.

Measured results (independent rebuild, 45/45 rc=0):

- coremark 50k: **4.43 s**
- linux 300k: **27.46 s**
- linux 1M: **91.51 s**
- fulltrap: **27.05 s**
- vs. official Verilator 5.052-32t: **3.99× coremark**, **3.61–3.68× linux**

## What changed

### 1. cptopdown

`topdown_iq_info_dpic` was rewritten from an O(N²) scalar loop into a rank-space bitset plus valid-entry filtering and popcount. This removes the measured critical-path task t1129 from the busiest worker.

The change lives in **YJMSTR/difftest**, branch **`opt/topdown-iq-bitset`**, commit `c71a7bc0a`.

### 2. dirty-chunk register commit

With `GSIM_MT_CONE_ACTIVITY=1`, the whole-block state commit `memcpy(Src,Dst)` is replaced by a **64-byte chunk comparison and copy of only the chunks that changed**. Most scalar values do not change between cycles, so most chunks no longer need to be written back, substantially reducing state-update cost.

The gsim-side change is commit `41c7fe8`.

## Dependencies

- Linux x86_64 (validated on AMD EPYC)
- A C++17 compiler; **clang++ is recommended**
- GNU make and Python 3
- **YJMSTR/difftest, branch `opt/topdown-iq-bitset`** (required for the cptopdown optimization)
- Frozen kunminghu-v3 FIRRTL (`SimTop.fir`; this document uses `/home/zhangyangjie/test/rtl-kunminghu-v3-frozen/SimTop.fir` as an example)
- NEMU: `riscv64-nemu-interpreter-so`
- Workloads: `coremark-2-iteration.bin` and `linux.bin`

## Quick start

### 1. Build the generator

```bash
make build-gsim -j
```

### 2. Generate the model (champion recipe)

```bash
export CELL=$PWD/out/champion
mkdir -p $CELL/gsim-compile/model

GSIM_THREADS=32 GSIM_MT_CONE_ACTIVITY=1 \
  build/gsim/gsim \
  --mt-mode=on \
  --mt-target-tasks=2400 \
  --mt-scheduler=heft \
  --mt-lookahead-window=64 \
  --cpp-max-size-KB=4096 \
  --sep-mod=__DOT__ --sep-aggr=__DOT__ \
  --dir $CELL/gsim-compile/model \
  /home/zhangyangjie/test/rtl-kunminghu-v3-frozen/SimTop.fir
```

For a dirty-chunk-off control, set `GSIM_MT_CONE_ACTIVITY=0` during generation and keep all other arguments unchanged.

### 3. Build the emulator

Run this in your XiangShan/difftest directory:

```bash
make gsim-build-emu -j48 \
  BUILD_DIR=$CELL \
  RTL_DIR=/home/zhangyangjie/test/rtl-kunminghu-v3-frozen \
  NOOP_HOME=/home/zhangyangjie/test/XiangShan \
  EMU_THREADS=32 \
  EMU_OPTIMIZE='-O3 -march=znver4 -DCPU_XIANGSHAN -DGSIM_MT_DENSE_OWNER_READY_FLAGS_COMPILE=1' \
  WITH_CHISELDB=0 WITH_CONSTANTIN=0 OBJCACHE=
```

Adjust `NOOP_HOME`, `BUILD_DIR`, and `RTL_DIR` if your XiangShan checkout is elsewhere.

### 4. Run and verify

Run these commands from the workload directory:

```bash
export GSIM_THREADS=32
export GSIM_MT_EXECUTOR=dense
export GSIM_MT_CPU_AFFINITY=auto
export NEMU_HOME=/path/to/nemu

# coremark 50k
$CELL/gsim-compile/emu -i coremark-2-iteration.bin \
  --diff riscv64-nemu-interpreter-so -b 0 -e 0 -C 50000 -I 67944

# linux steady-state window, 300k cycles
$CELL/gsim-compile/emu -i linux.bin \
  --diff riscv64-nemu-interpreter-so -b 0 -e 0 -C 300000

# fulltrap (natural GOOD TRAP at ~304k cycles)
$CELL/gsim-compile/emu -i coremark-2-iteration.bin \
  --diff riscv64-nemu-interpreter-so -C 700000
```

Example CPU pinning for 32 threads:

```bash
taskset -c 48-79 $CELL/gsim-compile/emu ...
```

**The generation thread count must match the runtime thread count.** If you change the worker count, regenerate the model. A useful task-count starting point is `75 × workers` (T16=1200, T32=2400, T48=3600, T64=4800).

## Validation results

Independent rebuild (no reused `.o` files and no hardlinks; 45/45 runs returned rc=0):

| Workload | cone2c (champion) | base2c (dirty-chunk off) | Official Verilator 5.052-32t |
|---|---:|---:|---:|
| coremark 50k | 4.43 s | 5.33 s | 17.677 s |
| linux 300k | 27.46 s | 32.80 s | 99.294 s |
| linux 1M | 91.51 s | 109.15 s | 336.952 s |
| fulltrap | 27.05 s | 32.54 s | 108.98 s |

Correctness gates:

- coremark: `67944/50000`
- linux: `86469/30000`; long-window endpoints `1,687,494/300,000` and `5,552,703/1,000,000`
- fulltrap: `GOOD TRAP pc=0x80001ca0`, `663758/304246`

## Notes

- Dirty-chunk commit is enabled by default. The historical recipe enables it explicitly.
- Use the generator built from this branch. Do not mix models generated by other branches or generators.
- Keep `--supernode-max-size` at its default (35) and `--cpp-max-size-KB` at 4096.
- Topdown computation is part of the simulated design, not optional debug-only code. Do not remove it merely to speed up the simulator; it still affects simulation behavior.
- The pre-fix t48/t64 scaling results are not the champion reference.

</details>
