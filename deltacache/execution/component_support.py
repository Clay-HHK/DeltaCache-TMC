"""Configuration and table helpers for component_engine."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import Any, Sequence

from deltacache.workloads.stream_cells import CellSpec


ARMS = (
    "fresh_naive",
    "fresh_statemat",
    "delta_transition_only",
    "query_reuse_only",
    "full_deltacache",
)
DELTA_ARMS = frozenset({"delta_transition_only", "full_deltacache"})


def require_empty_query_cache(cache: object, context: str) -> None:
    if cache.resident_bytes:
        raise RuntimeError(f"{context} retained query-cache bytes")


@dataclass
class AblationResult:
    arm_rows: list[dict[str, Any]]
    decision_rows: list[dict[str, Any]]
    storage_rows: list[dict[str, Any]]
    phase_rows: list[dict[str, Any]]
    summary: dict[str, Any]


@dataclass
class ArmObservation:
    row: dict[str, Any]
    transition_hashes: tuple[str, ...]
    query_hashes: tuple[tuple[str, ...], ...]
    route_rows: tuple[dict[str, Any], ...]
    phases: list[dict[str, Any]]


def ablation_cell_matrix(config: dict[str, Any]) -> list[CellSpec]:
    section = config["ablation"]
    workloads = (
        [str(value) for value in section["workloads"]]
        if "workloads" in section
        else [str(section["workload"])]
    )
    repeats = int(section["timing_repeats_per_cell"])
    cells: list[CellSpec] = []
    for dataset in config["datasets"]:
        for workload in workloads:
            for model_seed in (
                int(value) for value in config["seeds"]["model_seeds"]
            ):
                stream_seed = secrets.randbits(64)
                for ratio in section["query_delete_ratios"]:
                    cells.append(
                        CellSpec(
                            cell_id=(
                                f"e5|ablation|{dataset}|{workload}|q{ratio}"
                                f"|m{model_seed}"
                            ),
                            kind="ablation",
                            dataset=dataset,
                            workload=workload,
                            query_delete_ratio=int(ratio),
                            model_seed=model_seed,
                            stream_seed=stream_seed,
                            timing_repeats=repeats,
                        )
                    )
    expected = int(config["full_phase"]["total_distinct_cells"])
    if len(cells) != expected:
        raise ValueError(
            f"ablation config declares {expected} cells but enumerates {len(cells)}"
        )
    return cells


def ablation_smoke_cells() -> list[CellSpec]:
    return [
        CellSpec(
            cell_id="e5|smoke|ablation|q10|m41169",
            kind="ablation",
            dataset="synthetic_smoke",
            workload="formal-degree-weighted-quartet-v1",
            query_delete_ratio=10,
            model_seed=41169,
            stream_seed=501,
        )
    ]


def print_ablation_tables(
    arms: Sequence[dict[str, Any]], phases: Sequence[dict[str, Any]]
) -> None:
    totals = {
        arm: sum(
            int(row["elapsed_monotonic_ns"])
            for row in arms
            if row["arm"] == arm
        )
        for arm in ARMS
    }
    print("PER-ARM ELAPSED TOTALS (ns)")
    for arm in ARMS:
        print(f"  {arm:24s} {totals[arm]}")
    print("phase_timings.csv HEAD")
    print("cell_id,arm,repeat,step,phase,duration_ns,cuda_seconds")
    for row in phases[:8]:
        print(
            ",".join(
                str(row[field])
                for field in (
                    "cell_id",
                    "arm",
                    "repeat",
                    "step",
                    "phase",
                    "duration_ns",
                    "cuda_seconds",
                )
            )
        )
