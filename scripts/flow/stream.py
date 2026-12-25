"""Restore instruction locality after changing the worker schedule."""
from collections import defaultdict


def task_slots(g, lanes):
    # The ready emitter splits the sequence of task definitions across
    # MODEL0.cpp, MODEL1.cpp, ... . Preserve every non-task byte in each TU.
    files = defaultdict(list)
    bounds = []
    for t, (name, start, end) in enumerate(g.sources):
        start -= len(f'void {g.model}::mtTask{t}() {{\n')
        bounds.append((name, start, end + 2))
        files[name].append((start, end + 2))
    order = iter(t for lane in lanes for t in lane if t < len(bounds))
    for name in sorted(files, key=lambda p: int(p[len(g.model)-1:-4])):
        if lanes:
            files[name] = [(lo, hi, bounds[next(order)]) for lo, hi in sorted(files[name])]
        else:
            files[name] = [(lo, hi, (name, lo, hi)) for lo, hi in sorted(files[name])]
    return files


def write_unit(src, dest, data, slots, selects):
    """Copy whole methods, not their statements. Offsets refer to the native files."""
    data = memoryview(data)
    pos = 0
    with dest.open('wb') as out:
        for lo, hi, (name, start, stop) in slots:
            if data[lo:lo+5] != b'void ' or data[hi-2:hi] != b'\n}':
                raise ValueError('unexpected task boundary in ' + dest.name)
            out.write(data[pos:lo])
            pos = hi
            if name == dest.name:
                method = data[start:stop]
            else:
                with (src / name).open('rb') as unit:
                    unit.seek(start)
                    method = unit.read(stop - start)
            out.write(selects.lower(method) if selects else method)
        out.write(data[pos:])


def prefetch(model, lanes, entries, distance):
    """Hint the next code page, never evaluate a task, input or expression early."""
    # A thunk in flowOps would only fetch the dispatch trampoline. On the
    # x86-64 Itanium C++ ABI the first word of a nonvirtual member pointer
    # is the function address. Don't assume this ABI on other targets.
    methods = ',\n'.join('nullptr' if t in entries else f'&{model}::mtTask{t}'
                          for lane in lanes for t in lane)
    addresses = f'''#if !defined(__x86_64__) || !defined(__ELF__) || !defined(__GXX_ABI_VERSION)
#error "Flow code prefetch requires the x86-64 ELF C++ ABI"
#endif
static void ({model}::*const flowAddresses[])() = {{
{methods}
}};
'''
    # Never index a neighbouring lane. Forwarded ops use free functions
    # instead of mtTask; no member address is available for these entries.
    skip = 'begin && ' if entries else ''
    issue = f'''    unsigned later = static_cast<unsigned>(&op - ::flowOps) + {distance}u;
    if (later < ::flowBegin[worker + 1]) {{
      uintptr_t begin;
      __builtin_memcpy(&begin, ::flowAddresses + later, sizeof(begin));
      for (unsigned j = 0; {skip}j < 64; ++j)
        __builtin_prefetch(reinterpret_cast<void*>(begin + j * 64), 0, 2);
    }}
'''
    return addresses, issue
