# DeltaCache

Experiment code for DeltaCache.

DeltaCache is an execution layer for partitioned graph unlearning. Deletions
commit in arrival order, and every committed state and query answer equals that
of in-order retraining. Retrainings of the same partition still run in parallel:
each queued deletion is built on the training input that the deletions ahead of
it will leave behind, and its read key is checked at commit.

## Layout

| Path | Contents |
|---|---|
| `deltacache/core` | Transitions, read keys, prediction reuse, reference execution |
| `deltacache/state` | Backend state, graph operations, GIF and GraphRevoker cores |
| `deltacache/backends` | GCN, GraphSAGE and group-aggregation backend variants |
| `deltacache/execution` | Coordinator, sliding-window driver, worker pools, baselines |
| `deltacache/workloads` | Datasets, deletion streams, arrival traces, seeds |
| `experiments` | Experiment entry points |
| `configs` | Job lists, seeds and method configuration used in the paper |
| `tests` | Unit and integration tests |

## Setup

The paper's results were measured with Python 3.12, PyTorch 2.5.1 and PyG 2.6.1
on a server with four RTX 4090 GPUs. The runners use `cuda:0` to `cuda:3`.

```bash
pip install -r requirements.txt
python -m experiments.download_data --data-root data
python -m pytest tests
```

## Quick check

This runs on a small synthetic graph and needs the four GPUs but no dataset:

```bash
python -m experiments.end_to_end --dataset synthetic_smoke --data-root . \
    --smoke-coordinator deltacache --arms deltacache parallel_reference_w4 \
    --out outputs/smoke
```

## Reproducing the experiments

Each config file is a list of jobs. The campaign runner executes them one at a
time and waits for the four GPUs to be idle before each job:

```bash
python -m experiments.run_campaign --spec configs/end_to_end.json \
    --out outputs/end_to_end --data-root data
```

Rerunning the command with the same `--out` skips completed jobs. On other GPUs,
pass a substring of the device name, for example `--gpu-model T4`.

| Config | Paper |
|---|---|
| `end_to_end.json` | End-to-end time (Fig. 4); resources on Cora and PubMed (Table VII) |
| `online_service.json` | Online latency and backlog (Fig. 3); withdrawals (Table IV); merged deletion (Table V) |
| `sensitivity_ablation.json` | Ablation (Fig. 5); component steps (Table VI); `W`, `P`, `K` (Fig. 6); ogbn-arxiv (Fig. 5, Table VII) |
| `arxiv_ablation.json` | Ablation on ogbn-arxiv, five seeds (Fig. 5) |
| `backends_and_graphs.json` | GraphSAGE, GraphRevoker-style, Coauthor graphs (Table VIII) |
| `validation_keys.json` | Validation keys (Fig. 7) |

Fault injection (Supplementary Section S-2) runs on the CPU:

```bash
python -m experiments.fault_injection --out outputs/fault_injection
```

`online_service.json` first measures the throughput of parallel reference
execution on the current machine and scales the arrival rates by it.

## Arm names

| Name | Meaning |
|---|---|
| `deltacache` | Full system |
| `deltacache_no_speculation` | Same-owner builds serialized, all other optimizations kept |
| `deltacache_no_norm_cache` | GCN normalization recomputed every epoch |
| `deltacache_pipeline` | Pipeline and compact transport only |
| `parallel_reference`, `base` | Parallel reference execution |
| `distinct_owner_batch` | Distinct-owner batch scheduler |
| `merged_deletion` | One retraining per batch of queued deletions of an owner |

Suffixes give the window and worker count, for example `_w4_p4`.

## Outputs

Each run writes JSON and CSV files under `--out`: timings, reuse counts, and the
audit of every committed prefix against reference execution. A run whose
trajectory deviates from the reference is reported as failed, except in
`validation_keys`, where insufficient keys are expected to deviate.

## License

MIT, see `LICENSE`. Third-party code is listed in `THIRD_PARTY_NOTICES.md`.
