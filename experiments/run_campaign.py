#!/usr/bin/env python3
"""Run the jobs of a config file sequentially on four GPUs, resumable.

Rerunning with the same --out resumes: COMPLETE jobs are skipped, a failed job's
output is moved aside and the job is retried. A job that still fails after
--retries is recorded and the campaign continues; the final status is COMPLETE
or PARTIAL. CPU tests run before any GPU job, and each job waits for four idle
GPUs. {data}, {configs} and {out} in job arguments are replaced by --data-root,
the config directory and --out.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

GPU_MODEL = 'RTX 4090'
GPU_WAIT_SECONDS = 1800


def now():
    return datetime.now(timezone.utc).isoformat()


def check_jobs(jobs: list) -> None:
    ids = [job['id'] for job in jobs]
    if not jobs or len(set(ids)) != len(ids):
        raise ValueError('Nonempty unique job ids required')
    for job in jobs:
        for field in ('id', 'script'):
            if Path(job[field]).name != job[field] or job[field] in ('', '.', '..'):
                raise ValueError('Unsafe job path')
        if not job['script'].endswith('.py') or '--out' in job['argv']:
            raise ValueError('Invalid job script/output argument')


def check_gpus(gpus: str, compute: str, first: bool, model: str = GPU_MODEL) -> None:
    """`gpus` is nvidia-smi index,name,memory.used,utilization.gpu (csv, no header/units)."""
    rows = [[field.strip() for field in line.split(',')] for line in gpus.splitlines() if line.strip()]
    if (len(rows) != 4 or compute.strip() or any(model not in r[1] or int(r[2]) >= 500
            or (first and int(r[3]) != 0) for r in rows)):
        raise RuntimeError(f'Four free {model}s required; foreign job is not interrupted')


def query_gpus() -> tuple:
    gpus = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,utilization.gpu',
                                    '--format=csv,noheader,nounits'], text=True)
    compute = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                       '--format=csv,noheader'], text=True)
    return gpus, compute


def wait_for_gpus(first: bool, model: str = GPU_MODEL, timeout: float = GPU_WAIT_SECONDS, poll: float = 30) -> tuple:
    deadline = time.monotonic() + timeout
    while True:
        gpus, compute = query_gpus()
        try:
            check_gpus(gpus, compute, first, model)
            return gpus, compute
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(poll)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, default=Path('data'))
    parser.add_argument('--gpu-model', default=GPU_MODEL, help='substring required in the name of all four GPUs')
    parser.add_argument('--retries', type=int, default=1)
    args = parser.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    jobs = spec['jobs']
    check_jobs(jobs)
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    places = {'{data}': str(args.data_root.resolve()), '{configs}': str(args.spec.resolve().parent), '{out}': str(out)}
    def fill(text):
        for key, value in places.items():
            text = text.replace(key, value)
        return text
    def dump(name, value):
        (out/name).write_text(json.dumps(value, indent=2, sort_keys=True)+'\n')
    previous = json.loads((out/'status.json').read_text()) if (out/'status.json').exists() else {}
    state = dict(status='RUNNING', pid=os.getpid(), host=socket.gethostname(), source_root=str(source),
                 started_at_utc=now(), completed_jobs=[j for j in previous.get('completed_jobs', [])
                                                       if j in {job['id'] for job in jobs}],
                 failed_jobs=[], failures=previous.get('failures', []), active_stage='tests',
                 active_job=None, active_pid=None, resumed=bool(previous))
    def save():
        dump('status.json', state)
    dump(f"spec_{datetime.now().strftime('%Y%m%dT%H%M%S')}.json", spec)
    dump('BINDING.json', dict(source_root=str(source), spec=str(args.spec.resolve()), gpu_model=args.gpu_model,
                              jobs=jobs, tests=spec.get('cpu_tests', [])))
    env = dict(os.environ, PYTHONNOUSERSITE='1', CUDA_VISIBLE_DEVICES='0,1,2,3',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
               CUBLAS_WORKSPACE_CONFIG=':4096:8',
               PYTHONPATH=str(source))
    save()
    try:
        tests = spec.get('cpu_tests', [])
        if tests:
            with (out/'cpu_tests.log').open('w') as handle:
                result = subprocess.run([sys.executable, '-s', '-m', 'unittest', *tests, '-v'], cwd=source,
                                        env=dict(env, CUDA_VISIBLE_DEVICES=''), stdout=handle, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError('CPU tests failed; no GPU job started (see cpu_tests.log)')
        for job in jobs:
            if job['id'] in state['completed_jobs']:
                continue
            for attempt in range(args.retries + 1):
                job_out = out/job['id']
                if job_out.exists():
                    job_out.rename(out/f"{job['id']}.failed_{len(list(out.glob(job['id'] + '.failed_*'))) + 1}")
                state.update(active_stage='gpu_wait', active_job=job['id'], active_pid=None)
                save()
                # Wait for zero utilisation before every job: runners also check that GPUs are idle.
                gpus, compute = wait_for_gpus(True, args.gpu_model)
                dump(f"{job['id']}_preflight.json", dict(gpus=gpus, compute_processes=compute, utc=now(),
                                                         attempt=attempt))
                command = [sys.executable, '-s', '-m', f"experiments.{Path(job['script']).stem}",
                           '--out', str(job_out), *(fill(a) for a in job['argv'])]
                log = out/(f"{job['id']}.log" if attempt == 0 else f"{job['id']}.retry{attempt}.log")
                with log.open('w') as handle:
                    process = subprocess.Popen(command, cwd=source, env=env, stdout=handle, stderr=subprocess.STDOUT)
                    state.update(active_stage='job', active_pid=process.pid, active_command=command)
                    save()
                    code = process.wait()
                report = json.loads((job_out/'status.json').read_text()) if (job_out/'status.json').exists() else {}
                if code == 0 and report.get('status') == 'COMPLETE':
                    state['completed_jobs'].append(job['id'])
                    break
                tail = log.read_text(errors='ignore').strip().splitlines()[-3:]
                state['failures'].append(dict(job=job['id'], attempt=attempt, exit_code=code,
                                              job_status=report.get('status'), log_tail=tail, utc=now()))
                save()
            else:
                state['failed_jobs'].append(job['id'])
            state.update(active_pid=None)
            save()
        state.update(status='PARTIAL' if state['failed_jobs'] else 'COMPLETE',
                     active_stage=None, active_job=None, active_pid=None)
    except BaseException as error:
        state.update(status='FAILED', error=repr(error))
        raise
    finally:
        state['ended_at_utc'] = now()
        save()
    return 0 if state['status'] == 'COMPLETE' else 2


if __name__ == '__main__':
    sys.exit(main())
