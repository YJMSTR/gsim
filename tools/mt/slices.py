"""Emit AVX512BW payload-cached stripe wrappers for selected slice kernels."""

from collections import defaultdict
from pathlib import Path


def _read_chunks(path: Path) -> dict[int, list[tuple[int, int, list[tuple[int, int]]]]]:
    blocks: dict[int, list[tuple[int, int, list[tuple[int, int]]]]] = defaultdict(list)
    for line in path.read_text().splitlines():
        fields = line.split()
        if not fields or fields[0] == "reject":
            continue
        if len(fields) < 4:
            raise ValueError(f"malformed chunks row: {line}")
        try:
            task_id = int(fields[0])
            start = int(fields[1])
            length = int(fields[2])
            int(fields[3])
            reads = []
            for token in fields[4:]:
                address, size = token.split(":")
                reads.append((int(address), int(size)))
        except ValueError as error:
            raise ValueError(f"malformed chunks row: {line}") from error
        blocks[task_id].append((start, length, reads))
    return blocks


def emit(directory: Path, tasks: dict[int, tuple[int, int]]) -> set[int]:
    directory = Path(directory)
    blocks = _read_chunks(directory / "chunks.txt")
    externs: list[str] = []
    wrappers: list[str] = []
    cases: list[str] = []
    emitted: set[int] = set()

    for task_id in sorted(tasks):
        if task_id < 0 or task_id >= (1 << 32):
            continue
        offset, size = tasks[task_id]
        if offset < 0 or size <= 0 or size % 8 != 0:
            continue

        rows = sorted(blocks.get(task_id, ()), key=lambda row: row[0])
        if not 1 <= len(rows) <= 64:
            continue

        lines: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        cursor = 0
        valid = True
        for group, (start, length, reads) in enumerate(rows):
            if start != cursor or length <= 0 or length % 8 != 0 or length > size - start:
                valid = False
                break
            cursor += length
            for address, read_size in reads:
                if address < 0 or read_size <= 0 or not (
                    address + read_size <= offset or address >= offset + size
                ):
                    valid = False
                    break
                for position in range(address, address + read_size):
                    lines[position & ~63][group] |= 1 << (position & 63)
            if not valid:
                break
        if not valid or cursor != size:
            continue

        for start, _, _ in rows:
            externs.append(
                f'extern "C" void weft_{task_id}_{start}(const unsigned char*, unsigned char*);'
            )

        body = [
            f"void runSlice{task_id}(Model* model, uint64_t generation) {{",
            "  using Byte = unsigned char;",
            f"  constexpr uint64_t all = {(1 << len(rows)) - 1}ULL;",
            "  struct alignas(64) Cache {",
            "    const Byte* owner;",
            "    uint64_t generation;",
            f"    alignas(64) __m512i key[{max(1, len(lines))}];",
            f"    alignas(64) Byte payload[{size}];",
            "  };",
            "  static thread_local Cache cache{};",
            "  Byte* bytes = reinterpret_cast<Byte*>(model);",
            "  Byte* out = cache.payload;",
            "  const bool first = cache.owner != bytes || generation == 0 || cache.generation + 1 != generation;",
            "  uint64_t dirty = first ? all : 0;",
            "  cache.generation = generation;",
            "  cache.owner = bytes;",
        ]
        for index, (base, masks) in enumerate(sorted(lines.items())):
            union = 0
            per_mask: dict[int, int] = defaultdict(int)
            for group, mask in masks.items():
                union |= mask
                per_mask[mask] |= 1 << group
            body.extend([
                "  {",
                f"    __m512i value = _mm512_maskz_loadu_epi8({union}ULL, bytes + {base});",
                f"    uint64_t delta = _mm512_cmpneq_epi8_mask(value, cache.key[{index}]);",
                "    if (delta) {",
                f"      cache.key[{index}] = value;",
            ])
            for mask, subset in sorted(per_mask.items()):
                if mask == union:
                    body.append(f"      dirty |= {subset}ULL;")
                else:
                    body.append(f"      if (delta & {mask}ULL) dirty |= {subset}ULL;")
            body.extend(["    }", "  }"])

        for group, (start, _, _) in enumerate(rows):
            body.append(f"  if (dirty & {1 << group}ULL) weft_{task_id}_{start}(bytes, out);")

        body.extend([
            f"  std::memcpy(bytes + {offset}, out, {size});",
            "#ifdef GSIM_MT_CHECK",
            f"  unsigned char expected[{size}];",
            f"  std::memcpy(expected, bytes + {offset}, {size});",
            f"  (model->*original[{task_id}])();",
            f"  if (std::memcmp(expected, bytes + {offset}, {size}) != 0) std::abort();",
            "#endif",
            "}",
        ])
        wrappers.extend(body)
        wrappers.append("")
        cases.extend([
            f"  case {task_id}:",
            f"    runSlice{task_id}(d, generation);",
            "    return true;",
        ])
        emitted.add(task_id)

    lines_out = [
        "#include <cstdint>",
        "#include <cstdlib>",
        "#include <cstring>",
        "#include <immintrin.h>",
        "",
    ]
    lines_out.extend(externs)
    if externs:
        lines_out.append("")
    if wrappers:
        lines_out.append("namespace {")
        lines_out.append("")
        lines_out.extend(wrappers)
        lines_out.append("}  // namespace")
        lines_out.append("")
    lines_out.extend([
        "static inline bool runSlices(Model* d, unsigned task, uint64_t generation) {",
        "  switch (task) {",
        *cases,
        "  default:",
        "    (void)d;",
        "    (void)generation;",
        "    return false;",
        "  }",
        "}",
        "",
    ])
    (directory / "slices.cpp.inc").write_text("\n".join(lines_out))
    return emitted
