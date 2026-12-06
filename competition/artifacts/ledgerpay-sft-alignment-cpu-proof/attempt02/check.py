"""Exercise the public isolated CPU verifier on the unchanged twelve-case TRAIN cohort."""

import hashlib
import json
import shutil
from pathlib import Path

from datasets import Dataset, DatasetDict

from competition.ledgerpay.training_alignment import (
    aligned_chat_template,
    case_splits,
    decision_rows,
    verify_runtime_alignment,
)
from competition.ledgerpay.training_preflight import MODEL, REVISION

ROOT = Path("/proof")
OUTPUT = Path("/tmp/alignment-cpu-proof-attempt02.json")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    recipe = ROOT / "gemma-sft-aligned.yaml"
    recipe_bytes = recipe.read_bytes()
    config = json.loads(recipe_bytes)
    source = ROOT / "training-cases.jsonl"
    source_hash = sha(source)
    trajectories = [json.loads(line) for line in source.read_text().splitlines()]
    if len(trajectories) != 12:
        raise ValueError("Proof requires the original twelve training cases")
    split = case_splits(trajectories, 3)
    expected = {
        name: [row for trajectory in cases for row in decision_rows(trajectory)]
        for name, cases in split.items()
    }
    if sum(len(rows) for rows in expected.values()) != 28:
        raise ValueError("Original decision count changed")
    template_path = Path(config["chat_template"])
    template_path.parent.mkdir(parents=True, exist_ok=True)
    template_path.write_text(
        aligned_chat_template((ROOT / "tokenizer/chat_template.jinja").read_text())
    )
    dataset_path = Path(config["dataset"][0])
    DatasetDict(
        {name: Dataset.from_list(rows) for name, rows in expected.items()}
    ).save_to_disk(str(dataset_path), max_shard_size="8MB")
    # Seed the standard HF cache layout with ONLY the reviewed, anonymously obtained metadata.
    # The public resolver still uses hf_hub_download(token=False); this proof then resolves it offline.
    cache = Path("/tmp/ledgerpay-alignment-assets")
    snapshot = cache / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION
    snapshot.mkdir(parents=True, exist_ok=True)
    assets = {
        name: ROOT / "tokenizer" / name
        for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
    }
    assets["config.json"] = ROOT / "config.json"
    for name, path in assets.items():
        shutil.copyfile(path, snapshot / name)
    expected_hashes = {
        name: sha(path) for name, path in assets.items() if name != "config.json"
    }
    report = verify_runtime_alignment(
        dataset_path, expected, config, cache, expected_hashes
    )
    if source_hash != sha(source) or recipe.read_bytes() != recipe_bytes:
        raise ValueError("Original source or GPU recipe changed")
    report.update(
        attempt=2,
        source_cases=12,
        source_cases_sha256=source_hash,
        original_gpu_recipe_sha256=sha(recipe),
        original_gpu_recipe_unchanged=True,
        prior_failed_assumption="attempt01 incorrectly required the native final assistant marker to be masked",
        native_stock_policy_unchanged=True,
        full_replacement_training_dataset_exported=False,
        heldout_benchmark_input=False,
    )
    OUTPUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "decision_rows": report["decision_rows"],
                "actor_marker_tokens": report["actor_marker_token_count"],
                "output": str(OUTPUT),
            }
        )
    )


if __name__ == "__main__":
    main()
