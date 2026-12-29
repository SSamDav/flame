"""The candidate change now arrives as whole files, not as a unified diff.

A hand-written diff failed for real on 2026-12-29 in every way it can: hunk headers whose
counts did not match their bodies, context copied from the baseline instead of the base round,
and context that did not exist at all. `git apply --recount` plus a repair round with the real
file text fixed some of those and not others, so the loop asks for file contents instead.
These tests pin the parts that keep that safe: nothing outside allowed_paths, nothing outside
the checkout, and the contents actually land.
"""
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.auto import AutoError, _apply_files, _validate_files  # noqa: E402

ALLOWED = ['custom_models/hybrid', 'configs']


class ApplyFilesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.code = Path(self.tmp.name)
        (self.code/'custom_models'/'hybrid').mkdir(parents=True)
        (self.code/'custom_models'/'hybrid'/'modeling_hybrid.py').write_text('a = 1\nb = 2\n')

    def tearDown(self):
        self.tmp.cleanup()

    def test_writes_the_full_contents_over_an_existing_file(self):
        _apply_files(self.code, {'custom_models/hybrid/modeling_hybrid.py': 'a = 1\nb = 3\nc = 4\n'})
        self.assertEqual((self.code/'custom_models/hybrid/modeling_hybrid.py').read_text(), 'a = 1\nb = 3\nc = 4\n')

    def test_creates_a_file_that_did_not_exist(self):
        _apply_files(self.code, {'custom_models/hybrid/new_mixer.py': 'x = 1\n'})
        self.assertEqual((self.code/'custom_models/hybrid/new_mixer.py').read_text(), 'x = 1\n')

    def test_refuses_a_path_that_escapes_the_checkout(self):
        with self.assertRaises(AutoError):
            _apply_files(self.code, {'custom_models/../../outside.py': 'x = 1\n'})
        self.assertFalse((self.code.parent/'outside.py').exists())

    def test_validate_accepts_a_file_inside_allowed_paths(self):
        out = _validate_files({'configs/a.json': '{}\n'}, ALLOWED)
        self.assertEqual(list(out), ['configs/a.json'])

    def test_validate_rejects_a_file_outside_allowed_paths(self):
        for name in ('research/auto.py', 'tools/x.py', 'tasklets/data.py', '.git/config', 'README.md'):
            with self.assertRaises(AutoError):
                _validate_files({name: 'x\n'}, ALLOWED)

    def test_validate_rejects_shapes_it_cannot_apply(self):
        for bad in (None, {}, 'text', {'configs/a.json': ''}, {'/abs/a.json': 'x\n'}, {'configs/a.json': 3}):
            with self.assertRaises(AutoError):
                _validate_files(bad, ALLOWED)

    def test_validate_rejects_an_oversized_answer(self):
        with self.assertRaises(AutoError):
            _validate_files({'configs/a.json': 'x' * 600000}, ALLOWED)


if __name__ == '__main__':
    unittest.main()
