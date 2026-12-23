"""Exercise the actual held-out shell workflow with a local, CPU-only evaluator stub."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class HeldoutTest(unittest.TestCase):
    def run_workflow(self, fault=""):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "scripts").mkdir()
            script = root / "scripts/final_heldout.sh"
            shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts" / script.name, script)
            (root / "env.sh").write_text('systemd-inhibit() { python3 fake.py "$@"; }\n')
            (root / "fake.py").write_text("""
import json, os, sys
from pathlib import Path

out = Path(sys.argv[sys.argv.index('--out') + 1])
fault = os.environ['FAULT']
seeds = sys.argv[sys.argv.index('--seeds') + 1:sys.argv.index('--out')]
rows = [dict(task_id=t, init_state=i, seed=int(s), success=True, steps=42)
        for t in range(10) for i in range(10, 20) for s in seeds]
if out.stem == 'repeat_dp_aug_50k':
    if fault == 'steps': rows[0]['steps'] += 1
    if fault == 'success': rows[0]['success'] = False
    if fault == 'missing': rows.pop()
    if fault == 'duplicate': rows.append(rows[0])
    if fault == 'wrong seed': rows[0]['seed'] = 42
    if fault == 'extra': rows.append(dict(rows[0], task_id=10))
if out.stem == 'dp_aug_50k' and fault == 'duplicate reference':
    rows.append(rows[0])
if 'dp_aug_50k' in out.stem and fault == 'both missing':
    rows.pop(0)
out.write_text(json.dumps(rows))
if fault == 'evaluator' and out.stem == 'repeat_dp_aug_50k':
    sys.exit(7)
""")
            return subprocess.run(["bash", str(script)], text=True, capture_output=True,
                                  env=dict(os.environ, FAULT=fault))

    def test_first_repeat_mismatch_fails_the_workflow(self):
        result = self.run_workflow("steps")
        self.assertIn("mismatches 1 of 100", result.stdout)
        self.assertNotEqual(result.returncode, 0)

    def test_complete_repeats_allow_other_reference_seeds(self):
        result = self.run_workflow()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("mismatches 0 of 100"), 2)

    def test_invalid_repeats_and_evaluator_errors_are_fatal(self):
        for fault in ("missing", "both missing", "duplicate", "duplicate reference",
                      "extra", "wrong seed", "success", "evaluator"):
            with self.subTest(fault=fault):
                result = self.run_workflow(fault)
                self.assertNotEqual(result.returncode, 0)
                if fault == "evaluator":
                    self.assertEqual(result.returncode, 7)
