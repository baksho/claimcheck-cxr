"""Shared helpers for the benchmark pipeline (no heavy imports)."""
from __future__ import annotations

import json
import os
from typing import Iterable

LETTERS = "ABCDEF"


def load_metadata(data_dir: str) -> list[dict]:
    path = os.path.join(data_dir, "metadata.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found. Download ChestAgentBench first, e.g.\n"
            f"  huggingface-cli download wanglab/chestagentbench --repo-type dataset --local-dir {data_dir}\n"
            f"  unzip {data_dir}/figures.zip -d {data_dir}")
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def categories(row: dict) -> list[str]:
    c = row.get("categories", "")
    if isinstance(c, list):
        return [x.strip() for x in c if x.strip()]
    return [x.strip() for x in str(c).split(",") if x.strip()]


def qid(row: dict) -> str:
    return str(row.get("question_id") or f"{row['case_id']}_{row.get('question', '')[:40]}")


def image_paths(row: dict, data_dir: str) -> list[str]:
    imgs = row.get("images") or []
    if isinstance(imgs, str):
        imgs = [imgs]
    return [p if os.path.isabs(p) else os.path.join(data_dir, p) for p in imgs]


def read_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for l in f:
            l = l.strip()
            if l:
                try:
                    out.append(json.loads(l))
                except json.JSONDecodeError:   # half-written last line after a Colab disconnect
                    pass
    return out


def append_jsonl(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def rows_in_split(rows: Iterable[dict], split: dict, name: str) -> list[dict]:
    wanted = set(split[name]["question_ids"])
    return [r for r in rows if qid(r) in wanted]
