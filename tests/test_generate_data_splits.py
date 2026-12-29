"""The splits a run selects on must be disjoint, and the generator must prove it.

research/tasklets_runner.py trains on `train`, selects on `validation` and holds `test`
back, and research/evaluate.py fails closed on a wrong split. None of that is worth
anything if the three files overlap, and a shared seed is not a disjointness argument --
so this reads the files back and counts the overlap instead of trusting the names.
"""
import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT/'tasklets'/'generate_data.py'


def rows(path):
    with open(path, newline='') as handle:
        return [tuple(sorted(r.items())) for r in csv.DictReader(handle)]


class SplitTests(unittest.TestCase):
    def generate(self, out, *extra):
        subprocess.run([sys.executable, str(GENERATOR), '--task', 'reverse_copy',
                        '--num-train', '60', '--num-test', '20', '--seq-len', '16',
                        '--vocab-size', '64', '--seed', '3', '--output-dir', out, *extra],
                       check=True, capture_output=True)

    def test_splits_are_pairwise_disjoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.generate(tmp, '--num-validation', '30')
            train, validation, test = (rows(Path(tmp)/f'{s}.csv')
                                       for s in ('train', 'validation', 'test'))
            self.assertEqual((len(train), len(validation), len(test)), (60, 30, 20))
            self.assertEqual(set(train) & set(validation), set())
            self.assertEqual(set(train) & set(test), set())
            self.assertEqual(set(validation) & set(test), set())
            self.assertEqual(len(validation), len(set(validation)))

    def test_same_seed_reproduces_the_same_splits(self):
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            for out in (a, b):
                self.generate(out, '--num-validation', '30')
            for split in ('train', 'validation', 'test'):
                self.assertEqual((Path(a)/f'{split}.csv').read_bytes(),
                                 (Path(b)/f'{split}.csv').read_bytes())

    def test_no_validation_split_unless_asked(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.generate(tmp)
            self.assertFalse((Path(tmp)/'validation.csv').exists())
            self.assertTrue((Path(tmp)/'train.csv').exists())


if __name__ == '__main__':
    unittest.main()
