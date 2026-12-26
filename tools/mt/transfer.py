from pathlib import Path


def batches(moves):
    out = []
    end = 0
    for dst, n, const, arg in sorted(moves):
        if (
            not all(isinstance(v, int) and not isinstance(v, bool) for v in (dst, n, const, arg))
            or dst < end
            or n not in (1, 2, 4, 8)
            or const not in (0, 1)
            or dst > 0xFFFFFFFF
            or arg < 0
            or (not const and arg > 0x7FFFFFFFFFFFFFFF)
        ):
            raise ValueError("invalid transfer move")
        # Literals carry the unsigned bit pattern, not a pointer offset.
        if const and arg >= (1 << (8 * n)):
            raise ValueError("literal transfer value exceeds field width")
        if not out or dst != end or out[-1][0][0] // 64 != (dst + n - 1) // 64:
            out.append([])
        out[-1].append((dst, n, const, arg))
        end = dst + n
    return out


def emit(rows: dict[int, list[tuple[int, int, int, int]]], path: Path) -> None:
    if not rows:
        return

    lines = []

    def put(text):
        lines.append(text)

    put("#include <cstdint>")
    put("#include <cstdio>")
    put("#include <cstdlib>")
    put("#include <cstring>")
    put("using B = unsigned char;")
    put("template <unsigned N>")
    put("static inline __attribute__((always_inline)) void commit(B* d, const B* x) {")
    put("  std::memcpy(d, x, N);")
    put("}")
    put('extern "C" void spindle_group(void* model, unsigned site) {')
    put("  auto* p = static_cast<B*>(model);")
    put("  switch (site) {")

    for task, moves in sorted(rows.items()):
        if not isinstance(task, int) or isinstance(task, bool) or not 0 <= task <= 0xFFFFFFFF:
            raise ValueError("invalid task identifier")
        if not isinstance(moves, list) or not moves:
            raise ValueError("task transfer list must be a non-empty list")

        grouped = batches(moves)
        put(f"  case {task}: {{")
        for batch in grouped:
            start = batch[0][0]
            length = sum(n for _, n, _, _ in batch)
            if batch[-1][0] + batch[-1][1] != start + length or length > 64:
                raise ValueError("non-contiguous or oversized transfer batch")
            literal = bytearray(length)
            runs = []
            for dst, n, const, arg in batch:
                pos = dst - start
                if const:
                    literal[pos:pos + n] = arg.to_bytes(n, "little")
                elif runs and pos == runs[-1][0] + runs[-1][2] and arg == runs[-1][1] + runs[-1][2]:
                    runs[-1][2] += n
                else:
                    runs.append([pos, arg, n])

            put("    {")
            if len(runs) == 1 and runs[0][2] == length:
                value = f"p+{runs[0][1]}"
            else:
                storage = "static constexpr " if not runs else ""
                values = ",".join(str(byte) for byte in literal)
                put(f"      alignas(64) {storage}B x[{length}]={{{values}}};")
                for offset, source, size in runs:
                    put(f"      std::memcpy(x+{offset},p+{source},{size});")
                value = "x"
            put(f"      commit<{length}>(p+{start},{value});")
            put("    }")

        put("#ifdef GSIM_MT_CHECK")
        put("    static const struct { unsigned d, n, k; uint64_t v; } items[] = {")
        for dst, n, const, arg in moves:
            put(f"      {{{dst},{n},{const},{arg}ULL}},")
        put("    };")
        put("    for (const auto& item : items) {")
        put("      const B* s = item.k ? reinterpret_cast<const B*>(&item.v) : p + item.v;")
        put("      if (std::memcmp(p + item.d, s, item.n)) {")
        put('        std::fprintf(stderr, "transfer mismatch site=%u dst=%u\\n", site, item.d);')
        put("        std::abort();")
        put("      }")
        put("    }")
        put("#endif")
        put("    return;")
        put("  }")

    put("  default:")
    put("    std::abort();")
    put("  }")
    put("}")

    with path.open("w", encoding="utf-8") as source:
        source.write("\n".join(lines) + "\n")
