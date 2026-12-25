#!/usr/bin/env python3
"""Standalone fail-closed independent verification of a lane schedule plan.

Public API:
    check(g, info, lanes, parents, targets=()) -> dict (JSON serializable)

Raises WitnessError (ValueError subclass) on any failed invariant.  Never
reads or rescans model sources.  Transitive closure is stored as one Python
integer bitset per node (ancestors of v), avoiding all-pairs set/tuple blowup.

Contract (aligned with PI):
- lanes is a list of physical lanes, each a list of (task, mask) tuples.
  Mask 1: runs on instance 0 (single-instance mode uses mask 1 on all physical
  lanes).  Mask 2: runs on instance 1.  Mask 3: pure task that executes
  separately on BOTH instance 0 and instance 1 DUTs (so it may read/write
  private registers/RAM), but must not be external, opaque or in g.fixed.
- Process half affinity for unsafe masks: in dual mode (second bit active),
  mask 1 is restricted to the first lane half and mask 2 to the
  second lane half.  Mask 3 is unrestricted by half.
- Uniqueness: (task, mask) tuples are unique, and a task's masks have pairwise
  disjoint instance bits (so no instance executes a task twice).  Every
  original task 0..len(g.parents)-1 appears in lanes.
- parents maps every scheduled tuple to its immediate prerequisite tuples.
  Cross-half prerequisites are permitted; per instance i (bit 1 or 2), every
  original edge u in g.parents[v] (for v active in i) must hold by full
  explicit parent closure between endpoints active in instance i. A ticket
  can transmit order through an intermediate node in the other process.
- Deferred diagnostics belong to logical owner g.home[t] (not physical lane);
  buffers flush per logical owner and g.parents already carries their order.
  Since per-instance g.parents closure is enforced from explicit parents,
  diagnostic order per logical owner is preserved without extra cross-order
  constraints.
- targets: list of {'id': tid, 'after': [...]} not scheduled in lanes/parents.
  PI fires a target opportunistically after all dependencies in 'after'.
  'after' must explicitly include tid itself, every user of fields written by
  tid, and all D writers of target input/output register destinations (and
  coverage of original parents via after closure).  Computed from info only.
"""
from collections import defaultdict
import argparse
import json
import sys


class WitnessError(ValueError):
    """Raised when a plan fails closed verification."""


Q_BANK_PREFIX = b'mtRegisterSrcW'
D_BANK_PREFIX = b'mtRegisterDstW'


def _key_bytes(key):
    if isinstance(key, bytes):
        return key
    if isinstance(key, str):
        return key.encode('utf-8')
    raise WitnessError('field keys in info must be bytes or str')


def _reach(adj):
    """Return (topo, ancestor_bitsets) for adj[v] = parent indices of v.

    Raises WitnessError on cycles or self-loops.  anc[v] has bit u set iff u
    is a transitive parent of v.  Uses O(n) integers plus O(n) Python ints
    for graph rows -- no per-node sets of ancestors or pair tuples.
    """
    n = len(adj)
    indeg = [0] * n
    children = [[] for _ in range(n)]
    for v, ps in enumerate(adj):
        for u in ps:
            if u == v:
                raise WitnessError('dependency self-loop')
            children[u].append(v)
            indeg[v] += 1
    queue = [v for v in range(n) if indeg[v] == 0]
    topo = []
    head = 0
    while head < len(queue):
        v = queue[head]
        head += 1
        topo.append(v)
        for w in children[v]:
            indeg[w] -= 1
            if indeg[w] == 0:
                queue.append(w)
    if len(topo) != n:
        raise WitnessError('deadlock cycle in dependency graph')
    anc = [0] * n
    for v in topo:
        m = 0
        for u in adj[v]:
            if not (m & (1 << u)):
                m |= anc[u] | (1 << u)
        anc[v] = m
    return topo, anc


def _orig_anc(parents):
    n = len(parents)
    adj = []
    for ps in parents:
        if not isinstance(ps, (set, frozenset, list, tuple)):
            raise WitnessError('g.parents entries must be sets or sequences')
        row = set()
        for u in ps:
            if not isinstance(u, int) or isinstance(u, bool) or not 0 <= u < n:
                raise WitnessError('invalid task id in g.parents')
            if u not in row:
                row.add(u)
        adj.append(sorted(row))
    for v, row in enumerate(adj):
        if v in row:
            raise WitnessError('g.parents self-loop')
    _, anc = _reach(adj)
    return anc


def check(g, info, lanes, parents, targets=()):
    """Fail-closed plan verification; returns JSONable metrics on success."""
    if not hasattr(g, 'parents') or not isinstance(g.parents, list) or not g.parents:
        raise WitnessError('graph missing non-empty parents list')
    n = len(g.parents)
    orig_anc = _orig_anc(g.parents)
    fixed = set(getattr(g, 'fixed', set()))
    effects = set(getattr(g, 'effects', set()))
    home = list(getattr(g, 'home', []))
    if not home:
        raise WitnessError('graph missing home logical worker array')

    if info is None or not isinstance(info, (tuple, list)) or len(info) != 5:
        raise WitnessError('info must be resources.scan 5-tuple')
    readers, writers, opaque, _states, _ports = info
    opaque = set(opaque)

    # Index field accesses once from info (never rescan model bodies).
    task_writes = defaultdict(set)
    for f, ts in writers.items():
        fb = _key_bytes(f)
        for t in ts:
            task_writes[t].add(fb)
    task_reads = defaultdict(set)
    for f, ts in readers.items():
        fb = _key_bytes(f)
        for t in ts:
            task_reads[t].add(fb)

    # ---- lanes, tuple/mask validation, uniqueness, dual-mode affinity ------
    if not isinstance(lanes, (list, tuple)) or len(lanes) < 1:
        raise WitnessError('lanes must be a non-empty list of physical lanes')
    L = len(lanes)
    if L > 64:
        raise WitnessError('physical lane count exceeds 64-bit state masks')
    half = L // 2

    lane_pos = {}
    task_masks = defaultdict(int)
    dual = any(item[1] in (2, 3) for lane in lanes if isinstance(lane, (list, tuple))
               for item in lane if isinstance(item, tuple) and len(item) == 2)
    if dual and L < 2:
        raise WitnessError('dual-mode affinity requires at least 2 physical lanes')

    entries = 0
    mask_counts = {1: 0, 2: 0, 3: 0}
    half_counts = [0, 0]
    for w, lane in enumerate(lanes):
        if not isinstance(lane, (list, tuple)):
            raise WitnessError('each lane must be a sequence of tuples')
        for pos, item in enumerate(lane):
            if not isinstance(item, tuple) or len(item) != 2:
                raise WitnessError('lane entry must be a (task, mask) tuple')
            t, m = item
            if not isinstance(t, int) or isinstance(t, bool) or not 0 <= t < n:
                raise WitnessError('task id out of range')
            if isinstance(m, bool) or m not in (1, 2, 3):
                raise WitnessError('mask must be 1, 2 or 3')
            if t >= len(home):
                raise WitnessError('task id missing from g.home')
            if item in lane_pos:
                raise WitnessError('duplicate (task, mask) tuple in lanes')
            if task_masks[t] & m:
                raise WitnessError('task scheduled more than once in same instance')
            task_masks[t] |= m
            lane_pos[item] = (w, pos)
            entries += 1
            mask_counts[m] += 1
            half_counts[0 if w < half else 1] += 1
            # Process half affinity for unsafe masks applies in dual mode.
            if dual and m != 3:
                if m == 1 and w >= half:
                    raise WitnessError('process affinity: mask 1 outside first half in dual mode')
                if m == 2 and w < half:
                    raise WitnessError('process affinity: mask 2 outside second half in dual mode')
            if m == 3:
                # Pure task executed separately per DUT: private registers/RAM
                # are fine; external, opaque, effect or diagnostic/fixed is not.
                if t in fixed or t in effects or t in opaque:
                    raise WitnessError('mask 3 task touches external/opaque/fixed work')
        # end lane

    if any(task_masks[t] != (3 if dual else 1) for t in range(n)):
        raise WitnessError('every original task must appear in every instance')

    # ---- parents mapping consistency, non-forward local edges, acyclicity ---
    if not hasattr(parents, 'keys'):
        raise WitnessError('parents must be a mapping')
    scheduled_set = set(lane_pos.keys())
    if set(parents.keys()) != scheduled_set:
        raise WitnessError('parents keys must equal scheduled tuples exactly')

    key_list = sorted(scheduled_set, key=lane_pos.__getitem__)
    kidx = {k: i for i, k in enumerate(key_list)}
    exp_adj = [[] for _ in range(entries)]
    local_edges = 0
    remote_edges = 0
    cross_mask_edges = 0
    for idx, key in enumerate(key_list):
        ps = parents[key]
        if not isinstance(ps, (list, tuple, set, frozenset)):
            raise WitnessError('parents values must be collections of tuples')
        w, pos = lane_pos[key]
        seen = set()
        for p in ps:
            if not isinstance(p, tuple) or len(p) != 2 or p not in lane_pos:
                raise WitnessError('prerequisite is not a scheduled (task, mask) tuple')
            if p in seen:
                raise WitnessError('duplicate prerequisite tuple')
            seen.add(p)
            exp_adj[idx].append(kidx[p])
            pw, ppos = lane_pos[p]
            if pw == w:
                local_edges += 1
                if ppos >= pos:
                    raise WitnessError('same-lane prerequisite must be earlier in lane')
            else:
                remote_edges += 1
            if p[1] != key[1]:
                cross_mask_edges += 1
    # Ticket release/acquire transitivity crosses effect domains. Projecting
    # vertices before computing closure would lose such real synchronization.
    _, ancestors = _reach(exp_adj)
    # Also reject graphs that deadlock under strictly head-first service.
    combined = [row.copy() for row in exp_adj]
    for lane in lanes:
        for a, b in zip(lane, lane[1:]):
            combined[kidx[b]].append(kidx[a])
    _reach(combined)

    # ---- per-instance g.parents via full explicit parent closure -----------
    # Also verify original diagnostic chains (contained in g.parents) per
    # logical owner g.home[t] with no extra lane-order assumptions.
    instance_metrics = []
    for label in range(2 if dual else 1):
        bit = 1 << label
        nodes = {k[0]: kidx[k] for k in key_list if k[1] & bit}
        deps_verified = diag_deps_verified = 0
        for t, ni in nodes.items():
            for u in g.parents[t]:
                if not (ancestors[ni] & (1 << nodes[u])):
                    raise WitnessError(f'instance {label}: missing dependency {u} -> {t}')
                deps_verified += 1
                if t in fixed and t not in effects and u in fixed and u not in effects:
                    if home[u] == home[t]:
                        diag_deps_verified += 1
        instance_metrics.append(dict(instance=label, active_nodes=len(nodes),
                                     original_deps_verified=deps_verified,
                                     logical_owner_diag_edges=diag_deps_verified))

    # Logical owner summary for deferred diagnostics (g.home[t], not lane).
    diag_tasks = {t for t in fixed - effects if 0 <= t < n and t < len(home)}
    diag_owners = {home[t] for t in diag_tasks}
    # Sanity: original diagnostic chains remain ancestor-consistent in exp graph
    # for every instance in which both endpoints are active (implied above,
    # counted here as a metric without extra ordering constraints).

    # ---- targets: after must include tid, users and D writers (carrier) -----
    if targets is None:
        targets = []
    if not isinstance(targets, (list, tuple)):
        raise WitnessError('targets must be a list of dicts')
    seen_tids = set()
    target_metrics = []
    for entry in targets:
        if not isinstance(entry, dict) or set(entry.keys()) != {'id', 'after'}:
            raise WitnessError('target must be a dict with keys id and after')
        tid = entry['id']
        after = entry['after']
        if not isinstance(tid, int) or isinstance(tid, bool) or not 0 <= tid < n:
            raise WitnessError('target id must be a valid original task id')
        if tid in seen_tids:
            raise WitnessError('duplicate target id')
        seen_tids.add(tid)
        if not isinstance(after, list) or not after:
            raise WitnessError('target after must be a non-empty list of task ids')
        after_set = set()
        after_anc = 0
        for a in after:
            if not isinstance(a, int) or isinstance(a, bool) or not 0 <= a < n:
                raise WitnessError('after entries must be valid original task ids')
            after_set.add(a)
            after_anc |= orig_anc[a]

        # Users: all readers of fields written by target task tid (from info).
        users = set()
        for f in task_writes.get(tid, ()):
            users.update(readers.get(f, ()))
        users.discard(tid)
        # D writers: writers of destination-bank fields corresponding to
        # source-bank fields read by tid, plus D fields written by tid.
        d_writers = set()
        for f in (task_reads.get(tid, set()) | task_writes.get(tid, set())):
            if f.startswith(Q_BANK_PREFIX):
                df = D_BANK_PREFIX + f[len(Q_BANK_PREFIX):]
            elif f.startswith(D_BANK_PREFIX):
                df = f
            else:
                continue
            d_writers.update(writers.get(df, ()))
        d_writers.discard(tid)

        if tid not in after_set:
            raise WitnessError('target after must include tid itself')
        missing_users = users - after_set
        if missing_users:
            raise WitnessError('target after missing users of target outputs')
        missing_dw = d_writers - after_set
        if missing_dw:
            raise WitnessError('target after missing D writers')

        # Original parents of tid: since tid completes in lanes and per-instance
        # g.parents holds, waiting for tid covers them; still verify after's
        # closure also reaches direct original parents for explicitness.
        missing_parents = [u for u in g.parents[tid]
                           if u not in after_set and not (after_anc & (1 << u))]
        if missing_parents:
            raise WitnessError('target after closure misses original parents')

        target_metrics.append(dict(id=tid, after_count=len(after_set),
                                   users=len(users), d_writers=len(d_writers),
                                   direct_parents=len(g.parents[tid])))

    metrics = dict(
        ok=True,
        mode='dual' if dual else 'single',
        tasks=n,
        physical_lanes=L,
        half=half,
        entries=entries,
        mask_counts={str(k): mask_counts[k] for k in (1, 2, 3)},
        half_entries=half_counts,
        explicit_edges=sum(len(r) for r in exp_adj),
        local_explicit_edges=local_edges,
        remote_explicit_edges=remote_edges,
        cross_mask_edges=cross_mask_edges,
        instances=instance_metrics,
        diagnostic_tasks=len(diag_tasks),
        diagnostic_logical_owners=len(diag_owners),
        targets=len(target_metrics),
        target_detail=target_metrics,
    )
    json.dumps(metrics)  # verify JSON serializability before returning
    return metrics


class _Graph:
    def __init__(self, parents, home, fixed=(), effects=()):
        self.parents = parents
        self.home = home
        self.fixed = set(fixed)
        self.effects = set(effects)
        self.width = (max(home) + 1) if home else 2


def _single_base():
    """Single-instance plan using mask 1 on ALL physical lanes (0 and 1)."""
    # Tasks 0,1,2,3: 0 root, 1 user of 0, 2 diagnostic (home 0), 3 effect (home 1).
    g = _Graph([set(), {0}, {1}, {2}], home=[0, 0, 0, 1], fixed={2, 3}, effects={3})
    info = ({b'w': {1}}, {b'w': {0}}, {3}, {b'state_q'}, set())
    # L=2, half=1; single-instance mode (no mask 2) -> mask 1 allowed on lane 1 too.
    lanes = [[(0, 1), (1, 1), (2, 1)], [(3, 1)]]
    parents = {
        (0, 1): set(),
        (1, 1): {(0, 1)},
        (2, 1): {(1, 1)},
        (3, 1): {(2, 1)},
    }
    return g, info, lanes, parents


def _dual_base():
    """Dual-instance plan with pure mask 3 tasks and per-instance locals."""
    # Task 0 pure comb reading private Q (allowed in mask 3!), task 1 pure user,
    # task 2 diagnostic on logical owner home=0, task 3 opaque effect (home 1),
    # task 4 private local task (runs per instance via masks 1 and 2).
    g = _Graph([set(), {0}, {1}, set(), {1}], home=[0, 0, 0, 1, 0],
               fixed={2, 3}, effects={3})
    info = ({b'mtRegisterSrcW0.q': {0}, b'w0': {1}},
            {b'w0': {0}, b'w1': {1}}, {3}, {b'mtRegisterDstW0.q'}, set())
    # Dual mode: lane 0 in half 0 (mask 1 / 3), lane 1 in half 1 (mask 2 / 3).
    # Task 4 has mask 1 on lane 0 and mask 2 on lane 1 (disjoint instance bits).
    # Task 3 is an effect on logical owner home=1; schedule it mask 1 on lane 0.
    # Task 4 has per-instance local masks 1 (lane 0) and 2 (lane 1), disjoint bits.
    lanes = [
        [(0, 3), (1, 3), (2, 1), (3, 1), (4, 1)],
        [(2, 2), (3, 2), (4, 2)],
    ]
    parents = {
        (0, 3): set(),
        (1, 3): {(0, 3)},
        (2, 1): {(1, 3)},
        (3, 1): set(),
        (2, 2): {(1, 3)},
        (3, 2): set(),
        (4, 1): {(1, 3)},
        (4, 2): {(1, 3)},
    }
    return g, info, lanes, parents


def _setup_target_info(g, info, lanes, parents):
    # Target tid=1 writes b'out' (read by user task 2) and reads Q field
    # mtRegisterSrcW0.q whose D-bank counterpart is written by task 3.
    info[1][b'out'] = {1}
    info[0][b'out'] = {2}
    info[0][b'mtRegisterSrcW0.q'] = {1}
    info[1][b'mtRegisterDstW0.q'] = {3}


def _self_tests():
    tests = []

    def add(name, expect_ok, mode, mut, targets=None):
        tests.append((name, expect_ok, mode, mut, targets))

    # Single-instance mode (mask 1 on ALL physical lanes).
    add('single_mask1_on_all_physical_lanes_ok', True, 'single', lambda g, i, l, p: None)

    def bad_mask1_single_type(g, i, l, p):
        l[1][0] = (3, 4)
    add('invalid_mask_value_rejected', False, 'single', bad_mask1_single_type)

    def dup_tuple(g, i, l, p):
        l[0].append((0, 1))
    add('duplicate_tuple_rejected', False, 'single', dup_tuple)

    def same_inst_overlap(g, i, l, p):
        # (0,1) already exists; adding (0,3) overlaps mask 1 in instance 0.
        l[0].append((0, 3))
        p[(0, 3)] = set()
    add('overlapping_mask_same_instance_rejected', False, 'single', same_inst_overlap)

    def missing_task(g, i, l, p):
        l[1].clear()
        del p[(3, 1)]
    add('unscheduled_original_task_rejected', False, 'single', missing_task)

    def cycle_dep(g, i, l, p):
        p[(0, 1)] = {(1, 1)}  # backward same-lane + cycle
    add('cycle_or_backward_local_rejected', False, 'single', cycle_dep)

    def cross_lane_cycle(g, i, l, p):
        # Cross-lane cycle: (3,1) on lane 1 depends on (0,1)? already does via chain.
        # Create cycle (0,1) depends on (3,1) (remote) while (3,1) depends on (2,1)->(1,1)->(0,1).
        p[(0, 1)] = {(3, 1)}
    add('remote_deadlock_cycle_rejected', False, 'single', cross_lane_cycle)

    def break_gparents(g, i, l, p):
        # Remove explicit parent of (3,1) (different lane from task 2 -> lane order
        # on lane 0 cannot cover cross-lane edge).
        p[(3, 1)] = set()
    add('original_gparents_cross_lane_missing_rejected', False, 'single', break_gparents)

    def cross_lane_gparents_ok(g, i, l, p):
        # Keep (2,1) explicit parent via remote edge but drop (1,3)-style chain
        # from (1,1) which is same-lane? Instance closure is explicit-only: so
        # same-lane explicit edge must also remain. Instead add transitive path:
        # (3,1) parent {(2,1)} replaced by path through new explicit edges is
        # identical. Test redundant transitive parent: add (0,1) to (3,1) -> ok.
        p[(3, 1)] = {(2, 1), (0, 1)}
    add('explicit_closure_transitive_ok', True, 'single', cross_lane_gparents_ok)

    # Dual-instance mode and process half affinity for unsafe masks.
    add('dual_base_ok', True, 'dual', lambda g, i, l, p: None)

    def dual_mask1_wrong_half(g, i, l, p):
        # Move (2,1) mask 1 to lane 1 (second half) while (4,2) still makes dual.
        l[0].remove((2, 1))
        del p[(2, 1)]
        l[1].append((2, 1))
        p[(2, 1)] = {(1, 3)}
    add('dual_mask1_in_second_half_rejected', False, 'dual', dual_mask1_wrong_half)

    def dual_mask2_wrong_half(g, i, l, p):
        l[1].remove((4, 2))
        del p[(4, 2)]
        l[0].append((4, 2))
        p[(4, 2)] = {(1, 3)}
    add('dual_mask2_in_first_half_rejected', False, 'dual', dual_mask2_wrong_half)

    def mask3_reads_private_q_ok(g, i, l, p):
        # Base already has task 0 reading b'mtRegisterSrcW0.q' with mask 3; assert
        # states membership also does not block private RAM/register access.
        i[3].add(b'mtRegisterSrcW0.q')
    add('mask3_private_register_and_ram_access_ok', True, 'dual', mask3_reads_private_q_ok)

    def mask3_on_fixed_diag(g, i, l, p):
        l[0][2] = (2, 3)  # diagnostic task 2 (in g.fixed) given mask 3
        p[(2, 3)] = {(1, 3)}
        del p[(2, 1)]
    add('mask3_on_diagnostic_fixed_rejected', False, 'dual', mask3_on_fixed_diag)

    def mask3_on_opaque(g, i, l, p):
        for j in (1, 2):
            l[j-1].remove((4, j))
            del p[(4, j)]
        l[1].append((4, 3))
        p[(4, 3)] = {(1, 3)}
        i[2].add(4)
    add('mask3_on_opaque_rejected', False, 'dual', mask3_on_opaque)

    def cross_half_edge_allowed(g, i, l, p):
        # Mask-2 tuple (4,2) on lane 1 depends on mask-1-only tuple (2,1) on lane 0:
        # cross-half edge allowed! Instance 1 closure for (4,2): its original
        # parent is task 1, which is active in instance 1 via (1,3), and we add
        # explicit (1,3) as additional parent so instance-1 explicit closure holds.
        p[(4, 2)] = {(2, 1), (1, 3)}
        # Also mask-1 (4,1) depends on mask-2 (4,2)? Would create cycle via (4,2)? No.
        p[(4, 1)] = {(1, 3)}
    add('cross_half_prerequisite_edge_allowed_ok', True, 'dual', cross_half_edge_allowed)

    def cross_half_chain(g, i, l, p):
        p[(4, 2)] = {(2, 1)}
    add('shared_producer_released_via_other_instance', True, 'dual', cross_half_chain)

    def missing_producer(g, i, l, p):
        p[(4, 2)] = {(3, 1)}
    add('cross_half_without_producer_rejected', False, 'dual', missing_producer)

    def missing_instance(g, i, l, p):
        l[1].remove((2, 2))
        del p[(2, 2)]
    add('missing_second_instance_task_rejected', False, 'dual', missing_instance)

    def diag_same_logical_owner_across_lanes_ok(g, i, l, p):
        # Diagnostics ordered by g.parents on logical owner g.home[t]=0 but
        # placed on different physical lanes (2 on lane 0, 5 on lane 1) in
        # single-instance mode (mask 1 allowed on all physical lanes).
        g.parents = [set(), {0}, {1}, set(), {1}, {2}]
        g.home = [0, 0, 0, 1, 0, 0]
        g.fixed = {2, 5}
        g.effects = set()
        i[2].clear()
        l[:] = [[(0, 1), (1, 1), (2, 1), (4, 1)], [(5, 1), (3, 1)]]
        p.clear()
        p[(0, 1)] = set()
        p[(1, 1)] = {(0, 1)}
        p[(2, 1)] = {(1, 1)}
        p[(4, 1)] = {(1, 1)}
        p[(5, 1)] = {(2, 1)}  # cross-physical-lane explicit order for same owner
        p[(3, 1)] = {(5, 1)}  # same-lane parent earlier on lane 1
    add('diagnostic_same_logical_owner_cross_physical_lanes_ok', True, 'dual', diag_same_logical_owner_across_lanes_ok)

    # Targets (carrier): use single base with task 1 as target; user 2, D writer 3.
    add('target_after_complete_direct_ok', True, 'single', _setup_target_info,
        targets=[{'id': 1, 'after': [1, 2, 3]}])
    add('target_after_missing_tid_itself_rejected', False, 'single', _setup_target_info,
        targets=[{'id': 1, 'after': [0, 2, 3]}])  # 0 is parent of 1 but tid 1 absent -> must reject
    add('target_after_missing_user_rejected', False, 'single', _setup_target_info,
        targets=[{'id': 1, 'after': [1, 3]}])
    add('target_after_missing_d_writer_rejected', False, 'single', _setup_target_info,
        targets=[{'id': 1, 'after': [1, 2]}])
    add('target_after_bad_type_rejected', False, 'single', _setup_target_info,
        targets=[{'id': 1, 'after': 5}])
    add('target_after_unknown_id_rejected', False, 'single', _setup_target_info,
        targets=[{'id': 1, 'after': [1, 2, 3, 99]}])
    return tests


def run_self_test():
    results = []
    failed = 0
    for name, expect_ok, mode, mut, targets in _self_tests():
        g, info, lanes, parents = _single_base() if mode == 'single' else _dual_base()
        mut(g, info, lanes, parents)
        ok = True
        err = None
        try:
            metrics = check(g, info, lanes, parents, targets=targets or ())
            json.dumps(metrics)
        except WitnessError as e:
            ok = False
            err = str(e)
        except Exception as e:  # non-witness exception is a test failure
            ok = False
            err = 'unexpected %s: %s' % (type(e).__name__, e)
        unexpected_exc = bool(err and err.startswith('unexpected '))
        passed = (ok == bool(expect_ok)) and not unexpected_exc
        if not passed:
            failed += 1
        results.append(dict(name=name, expect_ok=bool(expect_ok), returned_ok=ok,
                            passed=passed, error=err))
    return dict(passed=failed == 0, total=len(results), failed=failed, cases=results)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Independent plan witness verifier')
    parser.add_argument('--self-test', action='store_true',
                        help='run finite synthetic edge tests and emit JSON report')
    args = parser.parse_args(argv)
    report = run_self_test()
    json.dump(report, sys.stdout, indent=2, sort_keys=True)
    sys.stdout.write('\n')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
