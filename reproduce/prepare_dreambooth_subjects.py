#!/usr/bin/env python
"""Download fixed DreamBooth subject folders from google/dreambooth."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from care_lora.dreambooth_utils import load_subject_classes, resolve_subjects, write_subject_info


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subjects", default="pilot", help="Split name from subjects.json or comma-separated subjects.")
    parser.add_argument("--subjects_file", default="dreambooth_subjects/subjects.json")
    parser.add_argument("--prompts_file", default="dreambooth_subjects/prompts_and_classes.txt")
    parser.add_argument("--repo_id", default="google/dreambooth")
    parser.add_argument("--output_dir", default="data/dreambooth")
    parser.add_argument("--cache_dir", default=None)
    return parser.parse_args()


def _subject_image_count(subject_dir: Path) -> int:
    suffixes = {".jpg", ".jpeg", ".png", ".webp"}
    if not subject_dir.exists() or not subject_dir.is_dir():
        return 0
    return sum(1 for file in subject_dir.iterdir() if file.is_file() and file.suffix.lower() in suffixes)


def _copy_subject(download_root: Path, subject: str, output_dir: Path) -> int:
    candidates = [
        download_root / "dataset" / subject,
        download_root / subject,
    ]
    source = next((path for path in candidates if path.exists() and path.is_dir()), None)
    if source is None:
        raise FileNotFoundError(f"Could not find subject {subject!r} under downloaded dataset root {download_root}")

    target = output_dir / subject
    target.mkdir(parents=True, exist_ok=True)
    copied = 0
    for file in source.iterdir():
        if file.is_file() and file.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            shutil.copy2(file, target / file.name)
            copied += 1
    if copied == 0:
        raise RuntimeError(f"Subject {subject!r} has no image files in {source}")
    return copied


def main():
    args = parse_args()
    here = Path(__file__).resolve().parent
    subjects_file = Path(args.subjects_file)
    prompts_file = Path(args.prompts_file)
    if not subjects_file.is_absolute():
        subjects_file = here / subjects_file
    if not prompts_file.is_absolute():
        prompts_file = here / prompts_file

    subjects = resolve_subjects(args.subjects, subjects_file)
    class_map = load_subject_classes(prompts_file)
    missing = [subject for subject in subjects if subject not in class_map]
    if missing:
        raise ValueError(f"Subjects missing from prompts/classes file: {missing}")

    output_dir = Path(args.output_dir)
    existing_counts = {subject: _subject_image_count(output_dir / subject) for subject in subjects}
    subjects_to_download = [subject for subject in subjects if existing_counts[subject] == 0]

    if not subjects_to_download:
        output_dir.mkdir(parents=True, exist_ok=True)
        write_subject_info(output_dir, subjects=subjects, class_map=class_map)
        summary = {
            "downloaded_subjects": [],
            "existing_counts": existing_counts,
            "subjects": subjects,
            "counts": existing_counts,
            "output_dir": str(output_dir),
        }
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return

    from huggingface_hub import snapshot_download

    allow_patterns = [f"dataset/{subject}/*" for subject in subjects_to_download]
    download_root = Path(
        snapshot_download(
            repo_id=args.repo_id,
            repo_type="dataset",
            allow_patterns=allow_patterns,
            cache_dir=args.cache_dir,
        )
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    new_counts = {subject: _copy_subject(download_root, subject, output_dir) for subject in subjects_to_download}
    counts = {**existing_counts, **new_counts}
    write_subject_info(output_dir, subjects=subjects, class_map=class_map)
    summary = {
        "downloaded_subjects": subjects_to_download,
        "existing_counts": existing_counts,
        "subjects": subjects,
        "counts": counts,
        "output_dir": str(output_dir),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
