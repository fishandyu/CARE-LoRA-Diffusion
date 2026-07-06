"""DreamBooth subject and prompt helpers."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List


LIVE_CLASSES = {"dog", "cat"}


def load_subject_splits(path: str | Path) -> Dict[str, List[str]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return {str(k): [str(x) for x in v] for k, v in data.items()}


def resolve_subjects(selection: str, split_file: str | Path) -> List[str]:
    splits = load_subject_splits(split_file)
    value = str(selection or "pilot").strip()
    if value in splits:
        return list(splits[value])
    return [item.strip() for item in value.split(",") if item.strip()]


def load_subject_classes(prompts_file: str | Path) -> Dict[str, str]:
    lines = Path(prompts_file).read_text(encoding="utf-8").splitlines()
    classes: Dict[str, str] = {}
    in_table = False
    for raw in lines:
        line = raw.strip()
        if line == "subject_name,class":
            in_table = True
            continue
        if in_table and (not line or line.lower() == "prompts"):
            break
        if in_table and "," in line:
            subject, class_token = line.split(",", 1)
            classes[subject.strip()] = class_token.strip()
    return classes


def is_live_subject(subject: str, class_token: str) -> bool:
    return str(class_token).strip().lower() in LIVE_CLASSES or str(subject).startswith(("dog", "cat"))


def _extract_templates_from_section(text: str, section_title: str) -> List[str]:
    start = text.find(section_title)
    if start < 0:
        return []
    rest = text[start:]
    next_match = re.search(r"\n[A-Z][A-Za-z ]+ Prompts\n", rest[len(section_title) :])
    if next_match is not None:
        rest = rest[: len(section_title) + next_match.start()]
    return re.findall(r"'([^']+)'\.format\(unique_token,\s*class_token\)", rest)


def load_prompt_templates(prompts_file: str | Path, *, live: bool) -> List[str]:
    text = Path(prompts_file).read_text(encoding="utf-8")
    title = "Live Subject Prompts" if live else "Object Prompts"
    templates = _extract_templates_from_section(text, title)
    if not templates:
        raise ValueError(f"No prompt templates found for section {title!r} in {prompts_file}")
    return templates


def build_eval_prompts(
    prompts_file: str | Path,
    *,
    subject: str,
    class_token: str,
    unique_token: str = "sks",
) -> List[str]:
    templates = load_prompt_templates(
        prompts_file,
        live=is_live_subject(subject, class_token),
    )
    return [template.format(unique_token, class_token) for template in templates]


def write_subject_info(output_dir: str | Path, *, subjects: Iterable[str], class_map: Dict[str, str]) -> None:
    payload = {
        subject: {
            "class": class_map.get(subject),
            "instance_prompt": f"a photo of sks {class_map.get(subject)}",
            "is_live": is_live_subject(subject, class_map.get(subject, "")),
        }
        for subject in subjects
    }
    out = Path(output_dir) / "subject_info.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
