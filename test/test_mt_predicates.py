"""Execute original, optimized and instrumented task bitcode on identical inputs."""
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT / 'build/gsim/mt-predicates'


def task(name, width):
    # The high bit has two independent producers. A one in either must
    # satisfy the comparison, while a wanted zero requires both to be zero.
    ty = f'i{width}'
    high = 1 << (width - 1)
    lines = [f'define void @{name}(ptr %state) {{',
             '  %v = load i32, ptr %state']
    word = '0'
    for i, bit in enumerate([high, high, 1, 2, 4, 8, 16, 32]):
        lines.extend([f'  %m{i} = and i32 %v, {1 << i}',
                      f'  %b{i} = icmp ne i32 %m{i}, 0',
                      f'  %t{i} = select i1 %b{i}, {ty} {bit}, {ty} 0',
                      f'  %w{i} = or {ty} {word}, %t{i}'])
        word = f'%w{i}'
    lines.extend([f'  %match = icmp eq {ty} {word}, {high}',
                  f'  %any = icmp ne {ty} {word}, 0',
                  f'  %low = trunc {ty} {word} to i7',
                  '  %wide = zext i7 %low to i32',
                  '  %shift = shl i32 %wide, 9',
                  '  %masked = and i32 %shift, 7680',
                  '  %lowMatch = icmp eq i32 %masked, 2560',
                  '  %x = select i1 %match, i32 1, i32 0',
                  '  %y = select i1 %any, i32 2, i32 0',
                  '  %z = select i1 %lowMatch, i32 4, i32 0',
                  '  %xy = or i32 %x, %y',
                  '  %out = or i32 %xy, %z',
                  '  store i32 %out, ptr %state', '  ret void', '}'])
    return '\n'.join(lines)


def evaluate(library, name):
    fn = getattr(library, name)
    fn.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    fn.restype = None
    trace = []
    for value in range(256):
        state = ctypes.c_uint32(value)
        fn(ctypes.byref(state))
        trace.append(state.value)
    return trace


class PredicateTest(unittest.TestCase):
    def setUp(self):
        config = os.environ.get('LLVM_CONFIG', 'llvm-config-23')
        self.bin = Path(subprocess.check_output([config, '--bindir'], text=True).strip())
        root = tempfile.TemporaryDirectory(prefix='mt-predicates-')
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)

    def assemble(self, text):
        subprocess.run([self.bin / 'llvm-as', '-o', 'input.bc'], input=text,
                       text=True, check=True, cwd=self.root)

    def compile(self, name, *extra):
        shared = self.root / (name + '.so')
        subprocess.run([self.bin / 'clang', '-O2', '-shared', '-fPIC', name + '.bc',
                        *extra, '-o', shared], check=True, cwd=self.root)
        return ctypes.CDLL(str(shared))

    def test_packed_controls(self):
        widths = (8, 32, 64, 65, 128, 257, 512, 513)
        names = ['_ZN4SBus7mtTask0Ev'] + [f'phase_body_{w}' for w in widths[1:]]
        self.assemble('\n'.join(task(n, w) for n, w in zip(names, widths)))
        (self.root / 'observe.c').write_text('''
unsigned checks, mismatches;
void observe(unsigned site, unsigned before, unsigned after) {
  ++checks;
  mismatches += before != after;
}
''')
        subprocess.run([TOOL, 'input.bc', '-o', 'opt.bc'], check=True, cwd=self.root)
        subprocess.run([TOOL, 'input.bc', '--check=observe', '-o', 'checked.bc'],
                       check=True, cwd=self.root)
        original = self.compile('input')
        optimized = self.compile('opt')
        checked = self.compile('checked', 'observe.c')
        checks = ctypes.c_uint.in_dll(checked, 'checks')
        errors = ctypes.c_uint.in_dll(checked, 'mismatches')
        expected = [(int(0 < v < 4) | (2 if v else 0) | (4 if (v >> 2) & 15 == 5 else 0))
                    for v in range(256)]
        for name, width in zip(names, widths):
            with self.subTest(width=width):
                prior = checks.value
                self.assertEqual(evaluate(original, name), expected)
                self.assertEqual(evaluate(optimized, name), expected)
                self.assertEqual(evaluate(checked, name), expected)
                # The narrow comparison remains eligible even for an input
                # wider than the pass can analyze.
                self.assertEqual(checks.value - prior, 256 * (3 if width <= 512 else 1))
                self.assertEqual(errors.value, 0)

    def test_host_code_is_untouched(self):
        self.assemble(task('device_callback', 64))
        subprocess.run([TOOL, 'input.bc', '-o', 'host.bc'], check=True, cwd=self.root)
        self.assertEqual((self.root / 'input.bc').read_bytes(), (self.root / 'host.bc').read_bytes())


if __name__ == '__main__':
    unittest.main()
