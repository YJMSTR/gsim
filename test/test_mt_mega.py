"""Adjacent-cycle hazards that cannot be represented by a retired prefix."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools/mt/mega'))
try:
    import cut
finally:
    sys.path.pop(0)


class CutTest(unittest.TestCase):
    def test_duplicate_reads_and_touching_ends(self):
        # Different implementations can report the same load more than once.
        # An unmerged parity sweep would miss the port write at byte 10.
        hits = cut._intersections([
            cut.Access(reads=[[8, 12], [9, 14]]),
            cut.Access(reads=[[10, 16]]),
            cut.Access(writes=[[10, 11]]),
            cut.Access(writes=[[14, 16]]),
            cut.Access(writes=[[15, 17]]),
        ])
        self.assertEqual(hits, [0b00100, 0b11100, 0b00011, 0b10010, 0b01010])

    def test_wire_holes_and_transitive_update(self):
        # A remote tail publishes operations 0 and 15 without an intervening
        # bank. Waiting on a bank for operations 1 and 2 cannot cover those
        # holes. Another lane is already ordered by the root's state input.
        banks = [0] * (3 * cut.WINDOW)
        banks[1] = (1 << 3) | (1 << 4)
        banks[2] = 1 << 4
        banks[32] = 1 << 6
        hazards = sum(1 << i for i in (0, 1, 2, 15, 16, 32))
        root = cut.Candidate(lane=1, delta=0, task=0, states=1 << 6)
        need, direct = cut._credits(root, 0, hazards, banks)
        self.assertEqual(need, (1 << 4) | (1 << 6))
        self.assertEqual(dict(direct), {0: 0x8001})

    def test_opaque_tail_waits_for_every_bank(self):
        # Any completed bank, including the local bank, certifies that an
        # opaque operation has retired. A disjoint wire still needs a credit.
        root = cut.Candidate(lane=1, delta=1, task=1, states=0)
        need, direct = cut._credits(root, 0, 0b11, [cut.ALL_BANKS, 0])
        self.assertEqual(need, 0)
        self.assertEqual(dict(direct), {0: 0b10})


if __name__ == '__main__':
    unittest.main()
