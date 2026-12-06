"""Verify the archived rule sources and distinguish fixed-data repeats from case batches."""

import gzip
import hashlib
import json
import sys
from pathlib import Path

UPSTREAM = "70cd62be9e925056afac9b8fa005bb72573079f8"
BASE = "f08583f65e4bb927f0f3d61d6d16daaa01ef7824"
RAW_MARKDOWN_SHA256 = {
    "terms.md.gz": "09e37c89362a03c1f3d6d1ea4b4c1a3e6cfb314f527ba16799ade3792f56f50e",
    "upstream-AGENTS.md.gz": "7f3d79ef6c10d39685c1ad41138472e5de6906bdf69f12dca30d5c84d5e90cee",
    "upstream-README.md.gz": "c20954a4ded9c13f154d51dd620db23873f84d372357299b8c4ccb0221fd56ab",
}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def file_record(path):
    raw = path.read_bytes()
    return {"bytes": len(raw), "sha256": digest(raw)}


def source_bytes(path):
    stored = path.read_bytes()
    raw = gzip.decompress(stored) if path.suffix == ".gz" else stored
    if path.name in RAW_MARKDOWN_SHA256:
        assert digest(raw) == RAW_MARKDOWN_SHA256[path.name]
        assert stored == gzip.compress(raw, mtime=0)
    return raw


def excerpt(path, needle):
    lines = source_bytes(path).decode().splitlines()
    matches = [(index + 1, line) for index, line in enumerate(lines) if needle in line]
    assert len(matches) == 1, (path.name, needle)
    line_number, text = matches[0]
    return {"source": f"sources/{path.name}", "line": line_number, "text": text}


def main(root):
    archive = root / "competition/artifacts/ledgerpay-evaluation-repeat-review"
    sources = archive / "sources"
    prior_receipt = json.loads((archive / "receipt.json").read_text())
    rules = {
        "terms_track_rules": excerpt(sources / "terms.md.gz", "2.4 Each Track"),
        "terms_workload": excerpt(sources / "terms.md.gz", "5.1 A result is valid"),
        "terms_judging": excerpt(sources / "terms.md.gz", "7.1 In optimization Tracks"),
        "all_track_manifest_sections": excerpt(sources / "upstream-AGENTS.md.gz", "Fill sections 1 to 3 and 7"),
        "generic_measurement": excerpt(sources / "upstream-AGENTS.md.gz", "at least three times each"),
        "current_manifest_repeats": excerpt(
            sources / "upstream-submission.yaml", "how many times you measured each side"
        ),
        "base_manifest_repeats": excerpt(sources / "base-submission.yaml", "how many times you measured each side"),
        "current_finetune_seeds": excerpt(sources / "upstream-submission.yaml", "ONE command that scores a model"),
        "base_finetune_seeds": excerpt(sources / "base-submission.yaml", "ONE command that scores a model"),
        "readme_finetune": excerpt(sources / "upstream-README.md.gz", "**Post-training (`ft-*`):**"),
        "readme_optimization_repeats": excerpt(sources / "upstream-README.md.gz", "Rows whose launches run long may"),
    }
    assert "**Last updated: November 26, 2026**" in source_bytes(sources / "terms.md.gz").decode()
    reports = root / "competition/artifacts/ledgerpay-evaluation20-r4/reports"
    contracts = archive / "old-report-contracts"
    contracts.mkdir(exist_ok=True)
    measurements, identifiers = [], {}
    for model in ("base", "trained"):
        total = 0
        for seed in (101, 202, 303):
            name = f"{model}-seed{seed}.json"
            raw = (reports / name).read_text()
            report = json.loads(raw)
            begin = raw.index('"evaluation_contract"') + len('"evaluation_contract"')
            begin = raw.index(":", begin) + 1
            while raw[begin].isspace():
                begin += 1
            value, length = json.JSONDecoder().raw_decode(raw[begin:])
            assert value == report["evaluation_contract"]
            target = contracts / name
            target.write_text(raw[begin : begin + length] + "\n")
            cases = report["cases"]
            ids = [row["case_id"] for row in cases]
            assert len(ids) == len(set(ids)) == report["case_count"] == 24
            assert report["seed"] == seed
            count = sum(row["task_success"] for row in cases)
            assert report["aggregate"]["task_success_rate"] == count / 24
            total += count
            identifiers[model, seed] = set(ids)
            measurements.append(
                {
                    "model": model,
                    "seed": seed,
                    "case_count": len(cases),
                    "task_success_count": count,
                    "completed_case_count": sum(row["completed"] for row in cases),
                    "case_ids": ids,
                    "evaluation_contract": value,
                    "source_report": str((reports / name).relative_to(root)),
                    "source_report_inventory": file_record(reports / name),
                    "raw_contract_fragment": str(target.relative_to(archive)),
                    "raw_contract_inventory": file_record(target),
                }
            )
        assert total == (12 if model == "base" else 8)
    for seed in (101, 202, 303):
        assert identifiers["base", seed] == identifiers["trained", seed]
    intersections = [
        {
            "seed_a": first,
            "seed_b": second,
            "case_id_intersections": len(identifiers["base", first] & identifiers["base", second]),
        }
        for first, second in ((101, 202), (101, 303), (202, 303))
    ]
    assert all(row["case_id_intersections"] == 0 for row in intersections)
    scenario_hashes = {row["evaluation_contract"]["scenarios_sha256"] for row in measurements}
    assert len(scenario_hashes) == 3
    frozen_path = root / "competition/artifacts/ledgerpay-compositional-v1/freeze-manifest.json"
    frozen = json.loads(frozen_path.read_text())
    assert frozen["case_count"] == 72 and frozen["cases_per_seed"] == 24
    assert frozen["seeds"] == [71001, 71002, 71003]
    assert frozen["maximum_action_attempts_per_model"] == 216
    assert len({item["scenarios_sha256"] for item in frozen["contracts"].values()}) == 3
    receipt = {
        "schema": 1,
        "reviewed_at_utc": prior_receipt["reviewed_at_utc"],
        "scope": "Read-only rule and existing-report review; no model, account or scoring calls; archived evidence only.",
        "upstream_revision": UPSTREAM,
        "upstream_revision_timestamp": "2026-12-06T02:58:32Z",
        "base_revision": BASE,
        "upstream_tip_check": {"command": "git ls-remote halo refs/heads/competition", "observed_tip": UPSTREAM},
        "source_urls": {
            "sources/terms.md.gz": "https://whitecircle.com/halo/competition/terms.md",
            "sources/upstream-AGENTS.md.gz": f"https://github.com/whitecircle/halo/blob/{UPSTREAM}/AGENTS.md",
            "sources/upstream-README.md.gz": f"https://github.com/whitecircle/halo/blob/{UPSTREAM}/README.md",
            "sources/upstream-submission.yaml": f"https://github.com/whitecircle/halo/blob/{UPSTREAM}/competition/submission.yaml",
            "sources/base-submission.yaml": f"https://github.com/whitecircle/halo/blob/{BASE}/competition/submission.yaml",
        },
        "source_archives": {
            f"sources/{path.name}": {
                "stored": file_record(path),
                "uncompressed": {"bytes": len(source_bytes(path)), "sha256": digest(source_bytes(path))},
                "compression": "gzip; mtime=0; no filename header" if path.suffix == ".gz" else "none",
                "excerpt_line_basis": "decompressed UTF-8 text splitlines",
            }
            for path in sorted(sources.iterdir())
        },
        "terms_last_updated": "2026-11-26",
        "rule_excerpts": rules,
        "interpretation": {
            "authority": "Conservative protocol interpretation, not an organizer eligibility decision.",
            "finding": "The generic manifest rule applies to every track. The FT template separately specifies three evaluation seeds. The reference-kit two-repeat exception describes optimization rows; it supplies no FT waiver.",
            "reconciliation": "Use the same fixed data across three passes; match each inference seed between base and trained models. Keep fixture-generation seeds separate from inference seeds.",
            "ambiguity": "The generic same-seed wording does not specify whether seeds may vary between matched pairs, while the FT template explicitly requests three seeds. Three matched inference seeds on the complete fixed pool satisfies the stronger same-data interpretation without claiming literal identical-seed replication.",
        },
        "old_report_measurements": measurements,
        "old_pairwise_case_intersections": intersections,
        "old_result": {
            "unique_cases": 72,
            "episodes_per_model": 72,
            "base_success_count": 12,
            "trained_success_count": 8,
            "description": "Three matched 24-case batches, not three full same-data repeats.",
            "archived_reports_modified": False,
            "numerical_results_preserved": True,
        },
        "original_compositional_freeze": {
            "path": str(frozen_path.relative_to(root)),
            "inventory": file_record(frozen_path),
            "case_count": 72,
            "fixture_generation_seeds": frozen["seeds"],
            "maximum_action_attempts_per_model": 216,
            "modified": False,
        },
        "recommended_prospective_execution": {
            "execution_protocol_id": "ledgerpay-compositional-v1-three-pass-v1",
            "status": "Recommendation only; actual wrapper hash and authorization are separate prospective records.",
            "fixed_pool": "Concatenate all 72 frozen cases in fixture-block order 71001, 71002, 71003; use identical ordered pool for every pass and both models.",
            "frozen_case_files_modified": False,
            "frozen_manifest_modified": False,
            "inference_seeds": [71001, 71002, 71003],
            "passes": 3,
            "episodes_per_pass": 72,
            "episodes_per_model": 216,
            "unique_cases_per_model": 72,
            "investigation_action_attempts_per_pass": 216,
            "investigation_action_attempts_per_model": 648,
            "canary_unique_questions": 24,
            "canary_episodes_per_model": 72,
            "canary_requests_per_model": 72,
            "total_request_limit_per_model": 720,
            "original_single_pass_action_limit": 216,
            "budget_change": "A new prospective execution manifest must explicitly declare the increased multiplicity and budget; original 216 is retained as historical single-pass metadata.",
            "reporting": "Report all per-pass outcomes with denominator 72, aggregate 216 case-evaluations as repeated observations of 72 unique cases, and retain failures. With temperature zero, seed changes need not produce distinct outputs; repeated observations are not independent extra test items.",
            "caps": "Review time, request, resource and credits bounds before any launch; this review authorizes no jobs.",
        },
    }
    (archive / "receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    inventory = {
        str(path.relative_to(archive)): file_record(path)
        for path in sorted(archive.rglob("*"))
        if path.is_file() and path.name != "inventory.json"
    }
    (archive / "inventory.json").write_text(json.dumps({"files": inventory}, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(
        json.dumps(
            {
                "files": len(inventory),
                "bytes": sum(row["bytes"] for row in inventory.values()),
                "receipt": file_record(archive / "receipt.json"),
                "old_result": receipt["old_result"],
            },
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
