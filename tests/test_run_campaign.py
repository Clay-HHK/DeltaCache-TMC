"""CPU checks for the resumable 4090 campaign driver: GPU gate, retries, resume."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import run_campaign as driver

IDLE = '\n'.join(f'{i}, NVIDIA GeForce RTX 4090, 1, 0' for i in range(4))
BUSY = IDLE.replace(', 1, 0', ', 900, 50')
FAKE_JOB = '''
import argparse
import json
import os
import sys
from pathlib import Path
p = argparse.ArgumentParser(); p.add_argument('--out', type=Path); p.add_argument('--name'); a = p.parse_args()
a.out.mkdir(parents=True)
control = Path(os.environ['FAKE_CONTROL'])
with (control / 'runs.txt').open('a') as h: h.write(a.name + '\\n')
for marker in (control / f'fail_once_{a.name}', control / f'fail_always_{a.name}'):
    if marker.exists():
        if 'once' in marker.name: marker.unlink()
        (a.out / 'status.json').write_text(json.dumps(dict(status='FAILED'))); sys.exit(1)
(a.out / 'status.json').write_text(json.dumps(dict(status='COMPLETE')))
'''


class GpuGateTests(unittest.TestCase):
    def test_four_idle_4090s_pass(self):
        driver.check_gpus(IDLE, '', first=True)

    def test_wrong_model_busy_or_foreign_process_fail(self):
        for gpus in (IDLE.replace('RTX 4090', 'Tesla T4'), IDLE.replace(', 1, 0', ', 900, 0', 1),
                     '\n'.join(IDLE.splitlines()[:3])):
            with self.assertRaisesRegex(RuntimeError, 'Four free'):
                driver.check_gpus(gpus, '', first=True)
        with self.assertRaisesRegex(RuntimeError, 'Four free'):
            driver.check_gpus(IDLE, '123, python, 500 MiB', first=True)
        driver.check_gpus(IDLE.replace(', 1, 0', ', 1, 7', 1), '', first=False)

    def test_gate_waits_for_idle_and_times_out(self):
        readings = iter([(BUSY, ''), (BUSY, ''), (IDLE, '')])
        with patch.object(driver, 'query_gpus', lambda: next(readings)), patch.object(driver.time, 'sleep'):
            self.assertEqual(driver.wait_for_gpus(True, timeout=100), (IDLE, ''))
        with patch.object(driver, 'query_gpus', lambda: (BUSY, '')), patch.object(driver.time, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'Four free'):
                driver.wait_for_gpus(True, timeout=0)

    def test_unsafe_jobs_are_rejected(self):
        for job in (dict(id='../x', script='a.py', argv=[]), dict(id='x', script='a.sh', argv=[]),
                    dict(id='x', script='a.py', argv=['--out', 'y'])):
            with self.assertRaises(ValueError):
                driver.check_jobs([job])


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.source, self.control, self.out = root/'src', root/'control', root/'out'
        (self.source/'experiments').mkdir(parents=True)
        (self.source/'experiments'/'fake_job.py').write_text(FAKE_JOB)
        self.control.mkdir()
        self.spec = root/'spec.json'
        self.spec.write_text(json.dumps(dict(cpu_tests=[], jobs=[
            dict(id=name, script='fake_job.py', argv=['--name', name]) for name in ('a', 'b', 'c')])))

    def tearDown(self):
        self.tmp.cleanup()

    def run_campaign(self):
        argv = ['--source', str(self.source), '--spec', str(self.spec), '--out', str(self.out)]
        with patch.object(driver, 'query_gpus', lambda: (IDLE, '')), \
                patch.dict(driver.os.environ, FAKE_CONTROL=str(self.control)):
            code = driver.main(argv)
        return code, json.loads((self.out/'status.json').read_text())

    def runs(self):
        return (self.control/'runs.txt').read_text().split()

    def test_failed_job_is_retried_once_and_campaign_completes(self):
        (self.control/'fail_once_b').touch()
        code, state = self.run_campaign()
        self.assertEqual((code, state['status'], state['completed_jobs']), (0, 'COMPLETE', ['a', 'b', 'c']))
        self.assertEqual(self.runs(), ['a', 'b', 'b', 'c'])
        self.assertEqual(len(list(self.out.glob('b.failed_*'))), 1)

    def test_persistent_failure_continues_then_resume_reruns_only_that_job(self):
        (self.control/'fail_always_b').touch()
        code, state = self.run_campaign()
        self.assertEqual((code, state['status'], state['failed_jobs']), (2, 'PARTIAL', ['b']))
        self.assertEqual(state['completed_jobs'], ['a', 'c'])
        (self.control/'fail_always_b').unlink()
        code, state = self.run_campaign()
        self.assertEqual((code, state['status'], state['completed_jobs']), (0, 'COMPLETE', ['a', 'c', 'b']))
        self.assertEqual(self.runs(), ['a', 'b', 'b', 'c', 'b'])
        self.assertTrue(state['resumed'])


if __name__ == '__main__':
    unittest.main()
