"""A model-written patch is the most fragile input the loop takes.

We hit both failure modes for real on 2026-12-29: a hunk header whose counts did not match
its body, and context lines that did not exist in the file. `--recount` covers the first by
itself; the second is why the model gets git's error back and a bounded number of retries.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.auto import AutoError, _apply_patch  # noqa: E402

NL = chr(10)


def _git(cwd, *args):
    return subprocess.run(['git', *args], cwd=cwd, text=True, capture_output=True, check=True)


class PatchApplyTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)/'repo'
        self.repo.mkdir()
        _git(self.repo, 'init', '-q')
        _git(self.repo, 'config', 'user.email', 't@example.com')
        _git(self.repo, 'config', 'user.name', 't')
        (self.repo/'a.txt').write_text(NL.join(['one', 'two', 'three', 'four']) + NL)
        _git(self.repo, 'add', 'a.txt')
        _git(self.repo, 'commit', '-qm', 'base')
        self.patch = self.repo/'p.patch'

    def tearDown(self):
        self.tmp.cleanup()

    def _patch(self, header, body):
        return NL.join(['diff --git a/a.txt b/a.txt', '--- a/a.txt', '+++ b/a.txt', header] + body) + NL

    def test_wrong_hunk_counts_are_recounted_without_the_model(self):
        # body inserts one line, but the header claims the new side is still 4 lines
        self.patch.write_text(self._patch('@@ -1,4 +1,4 @@',
                                          [' one', ' two', '+inserted', ' three', ' four']))
        calls = []

        def repair(error, current):
            calls.append(error)
            return None

        attempts = _apply_patch(self.repo, self.patch, repair)
        self.assertEqual(attempts, 0)
        self.assertEqual(calls, [], 'recount alone should have sufficed')
        self.assertEqual((self.repo/'a.txt').read_text(), NL.join(['one', 'two', 'inserted', 'three', 'four']) + NL)

    def test_context_that_does_not_exist_is_repaired_by_the_model(self):
        self.patch.write_text(self._patch('@@ -1,4 +1,5 @@',
                                          [' one', ' two', '+inserted', ' five', ' four']))
        seen = []

        def repair(error, current):
            seen.append(error)
            return self._patch('@@ -1,4 +1,5 @@', [' one', ' two', '+inserted', ' three', ' four'])

        attempts = _apply_patch(self.repo, self.patch, repair)
        self.assertEqual(attempts, 1)
        self.assertEqual(len(seen), 1)
        self.assertIn('five', seen[0])
        self.assertEqual((self.repo/'a.txt').read_text(), NL.join(['one', 'two', 'inserted', 'three', 'four']) + NL)

    def test_unrepairable_patch_blocks_the_round(self):
        self.patch.write_text(self._patch('@@ -1,4 +1,5 @@', [' one', ' two', '+x', ' five', ' four']))
        with self.assertRaises(AutoError):
            _apply_patch(self.repo, self.patch, lambda error, current: None)
        self.assertEqual((self.repo/'a.txt').read_text(), NL.join(['one', 'two', 'three', 'four']) + NL)


if __name__ == '__main__':
    unittest.main()
