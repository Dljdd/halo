"""Extract a project-heldout anatomy canary from the already cached, pinned public source."""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import pyarrow.parquet as parquet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    raw = args.source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "cb88f5920b67ab290dd23a825f8e3826d01d8f48d99ad4931a8b0003a952a211":
        raise ValueError("MMLU source differs from the previously verified pinned revision")
    prior_raw = args.prior.read_bytes()
    if hashlib.sha256(prior_raw).hexdigest() != "04928cd431f3264b702a0483f5548913d4075266660eb793b49522ea116c96cd":
        raise ValueError("Historical canary identity changed")
    prior = [json.loads(line) for line in prior_raw.splitlines()]

    def normalize(text):
        return " ".join(text.lower().split())

    old_text = {normalize(row["question"]) for row in prior}
    old_ids = {row["id"] for row in prior}
    source = parquet.read_table(args.source).to_pylist()
    candidates = [(index, row) for index, row in enumerate(source) if normalize(row["question"]) not in old_text]
    random.Random(args.seed).shuffle(candidates)
    selected = candidates[:24]
    rows = [
        {
            "id": f"cais/mmlu:anatomy:test:{index:05d}",
            "question": row["question"],
            "choices": row["choices"],
            "answer": row["answer"],
        }
        for index, row in selected
    ]
    if (
        len(rows) != 24
        or len({normalize(row["question"]) for row in rows}) != 24
        or {row["id"] for row in rows}.intersection(old_ids)
    ):
        raise ValueError("Fresh project canary overlaps or is incomplete")
    payload = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "questions.jsonl").write_bytes(payload)
    provenance = {
        "schema": 1,
        "question_count": 24,
        "questions_sha256": hashlib.sha256(payload).hexdigest(),
        "source_dataset": "cais/mmlu",
        "source_revision": "c30699e8356da336a370243923dbaf21066bb9fe",
        "source_path": "anatomy/test-00000-of-00001.parquet",
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "source_row_count": len(source),
        "selection_seed": args.seed,
        "prior_questions_sha256": hashlib.sha256(prior_raw).hexdigest(),
        "normalized_question_overlap": 0,
        "identifier_overlap": 0,
        "answer_index_base": 0,
        "license": "MIT",
        "citation": "Hendrycks et al., Measuring Massive Multitask Language Understanding, ICLR 2021",
        "paper": "https://arxiv.org/abs/2009.03300",
        "additional_requested_citation": "https://arxiv.org/abs/2008.02275",
        "scope": "New to this project's evaluation only; public MMLU may be in base-model pretraining. A 24-question anatomy canary is not a full general-regression benchmark.",
        "transformation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    (args.output / "manifest.json").write_text(json.dumps(provenance, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps(
            {"questions": 24, "questions_sha256": provenance["questions_sha256"], "overlap_with_old_project_canary": 0}
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
