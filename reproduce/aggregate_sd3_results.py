#!/usr/bin/env python
"""Aggregate SD3 DreamBooth LoRA/CARE-LoRA train and eval metrics."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

from care_lora.dreambooth_utils import resolve_subjects


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root_dir", default="outputs/sd3_dreambooth")
    parser.add_argument("--subjects", default="pilot")
    parser.add_argument("--subjects_file", default="dreambooth_subjects/subjects.json")
    parser.add_argument("--methods", default="lora,care_lora")
    parser.add_argument("--seeds", default="0,21,42")
    parser.add_argument("--base_seeds", default="0")
    parser.add_argument("--output_json", default=None)
    parser.add_argument("--output_csv", default=None)
    return parser.parse_args()


def _load_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _std(values):
    values = [float(v) for v in values if v is not None]
    if len(values) < 2:
        return 0.0 if values else None
    return statistics.stdev(values)


def _cuda_mb(train: dict, kind: str):
    mb_key = f"peak_cuda_{kind}_mb"
    mib_key = f"peak_cuda_{kind}_mib"
    bytes_key = f"peak_cuda_{kind}_bytes"
    if mb_key in train:
        return train[mb_key]
    if bytes_key in train:
        return float(train[bytes_key]) / 1_000_000
    if mib_key in train:
        return float(train[mib_key]) * 1024 * 1024 / 1_000_000
    return None


def _train_minutes(train: dict):
    if "total_training_time_minutes" in train:
        return train["total_training_time_minutes"]
    if "total_training_time_seconds" in train:
        return float(train["total_training_time_seconds"]) / 60.0
    return None


def _parse_int_list(value: str):
    return [int(x.strip()) for x in str(value or "").split(",") if x.strip()]


def _is_base_method(method: str) -> bool:
    return str(method or "").strip().lower().replace("-", "_") in {"base", "baseline", "no_lora", "none"}


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    subjects_file = Path(args.subjects_file)
    if not subjects_file.is_absolute():
        subjects_file = here / subjects_file
    subjects = resolve_subjects(args.subjects, subjects_file)
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    seeds = _parse_int_list(args.seeds)
    base_seeds = _parse_int_list(args.base_seeds)
    seeds_by_method = {method: (base_seeds if _is_base_method(method) else seeds) for method in methods}
    root = Path(args.root_dir)

    rows = []
    by_key = {}
    for method in methods:
        for subject in subjects:
            for seed in seeds_by_method[method]:
                run_dir = root / method / subject / f"seed{seed}"
                train = _load_json(run_dir / "train_metrics.json") or {}
                eval_metrics = _load_json(run_dir / "eval" / "metrics.json") or {}
                row = {
                    "method": method,
                    "subject": subject,
                    "seed": seed,
                    "DINO": eval_metrics.get("DINO"),
                    "CLIP-I": eval_metrics.get("CLIP-I"),
                    "CLIP-T": eval_metrics.get("CLIP-T"),
                    "Peak CUDA Allocated MB": _cuda_mb(train, "allocated"),
                    "Peak CUDA Reserved MB": _cuda_mb(train, "reserved"),
                    "Total Train Time min": _train_minutes(train),
                    "Average Step Time s": train.get("average_step_time_seconds"),
                }
                rows.append(row)
                by_key[(method, subject, seed)] = row

    for row in rows:
        lora_row = by_key.get(("lora", row["subject"], row["seed"]))
        lora_time = lora_row.get("Total Train Time min") if lora_row else None
        cur_time = row.get("Total Train Time min")
        row["Time Rate"] = (
            float(cur_time) / float(lora_time)
            if cur_time is not None and lora_time not in (None, 0)
            else None
        )

    seed_level = {}
    for method in methods:
        seed_level[method] = {}
        for seed in seeds_by_method[method]:
            seed_rows = [row for row in rows if row["method"] == method and row["seed"] == seed]
            seed_level[method][str(seed)] = {
                metric: _mean(row.get(metric) for row in seed_rows)
                for metric in ["DINO", "CLIP-I", "CLIP-T", "Peak CUDA Allocated MB", "Peak CUDA Reserved MB", "Total Train Time min", "Time Rate", "Average Step Time s"]
            }

    main_table = {}
    for method in methods:
        main_table[method] = {}
        for metric in ["DINO", "CLIP-I", "CLIP-T", "Peak CUDA Allocated MB", "Peak CUDA Reserved MB", "Total Train Time min", "Time Rate", "Average Step Time s"]:
            values = [seed_level[method][str(seed)].get(metric) for seed in seeds_by_method[method]]
            main_table[method][metric] = {"mean": _mean(values), "std": _std(values)}

    summary = {
        "subjects": subjects,
        "seeds": seeds,
        "base_seeds": base_seeds,
        "seeds_by_method": {method: seeds_by_method[method] for method in methods},
        "methods": methods,
        "main_table": main_table,
        "seed_level": seed_level,
        "rows": rows,
    }

    output_json = Path(args.output_json) if args.output_json else root / "aggregate_summary.json"
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")

    output_csv = Path(args.output_csv) if args.output_csv else root / "aggregate_rows.csv"
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "method",
            "subject",
            "seed",
            "DINO",
            "CLIP-I",
            "CLIP-T",
            "Peak CUDA Allocated MB",
            "Peak CUDA Reserved MB",
            "Total Train Time min",
            "Average Step Time s",
            "Time Rate",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"main_table": main_table, "output_json": str(output_json)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
