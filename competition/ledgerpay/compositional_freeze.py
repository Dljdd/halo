"""Local-only freeze and verification for the untouched compositional evaluation."""

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict
from datetime import datetime, timedelta
from pathlib import Path

from .compositional import (
    CASES_PER_SEED,
    FAMILIES,
    SEEDS,
    build_compositional_scenarios,
    validate_compositions,
    witness_investigation,
)
from .domain import Scenario
from .protocol import PROTOCOL_VERSION

SOURCE_FILES = (
    "compositional.py",
    "compositional_freeze.py",
    "domain.py",
    "protocol.py",
    "evaluation.py",
    "investigation.py",
    "hosted.py",
    "policy.py",
    "baseline.py",
    "scenarios.py",
)
TEST_FILES = ("tests/test_compositional.py", "tests/test_compositional_freeze.py")
FROZEN_FILES = ("frozen_eval_cases.jsonl", "frozen_eval_fixtures.jsonl")
IDENTIFIER_FIELDS = frozenset({"case_id", "order_id", "leg_id", "record_id", "evidence_id", "transfer_id"})


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, default=sorted, allow_nan=False)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _source_hashes() -> dict[str, str]:
    root = Path(__file__).parent
    return {name: _sha((root / name).read_bytes()) for name in SOURCE_FILES}


def evaluation_contract(scenarios: Sequence[Scenario]) -> dict:
    """Match the existing model evaluator contract, without changing its grader."""
    sources = _source_hashes()
    return {
        "protocol_version": PROTOCOL_VERSION,
        "scenarios_sha256": _sha(_json([asdict(s) for s in scenarios]).encode()),
        **{f"{name}_sha256": sources[f"{name}.py"] for name in ("evaluation", "protocol", "domain", "investigation")},
    }


def _identifiers(value) -> set[str]:
    found = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key in IDENTIFIER_FIELDS and isinstance(item, str):
                found.add(item)
            elif key == "evidence_ids" and isinstance(item, list):
                found.update(v for v in item if isinstance(v, str))
            found.update(_identifiers(item))
    elif isinstance(value, list):
        for item in value:
            found.update(_identifiers(item))
    elif isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        try:
            parsed = json.loads(value)
        except ValueError:
            pass
        else:
            found.update(_identifiers(parsed))
    return found


def causal_signature(scenario: Scenario | dict) -> str:
    """Hash visible causal structure after removing IDs, exact amounts and wall-clock dates.

    This checks normalized structural overlap, not arbitrary semantic similarity. Identity multiplicity,
    per-leg attribution, source, money/finality predicates and event/arrival ordering remain represented.
    """
    raw = asdict(scenario) if isinstance(scenario, Scenario) else scenario
    case = raw["case"]
    legs = case["legs"]
    indexes = {leg["leg_id"]: index for index, leg in enumerate(legs)}
    evidence = {
        item["evidence_id"]: item
        for item in (*case["initial_evidence"], *raw.get("evidence_store", []))
        if item["observed_at"] <= case["as_of"] and item["leg_id"] in indexes
    }
    times = sorted({item["facts"].get("event_at", item["observed_at"]) for item in evidence.values()})
    arrivals = sorted({item["observed_at"] for item in evidence.values()})
    descriptors = []
    for item in evidence.values():
        index = indexes[item["leg_id"]]
        leg, facts = legs[index], item["facts"]
        values = {}
        for key, value in facts.items():
            if key in {"event_at", "transfer_id"}:
                continue
            if key in {"asset", "network"}:
                values[key] = "match" if value == leg[key] else "mismatch"
            elif key == "amount_minor" and type(value) is int:
                net = leg["amount_minor"] - leg["fee_minor"]
                values[key] = "equal_net" if value == net else "below_net" if value < net else "above_net"
            elif type(value) is int:
                values[key] = "integer"  # exact sampled amounts do not establish non-overlap
            else:
                values[key] = value
        if "confirmations" in facts and "required_confirmations" in facts:
            values["confirmation_requirement_met"] = facts["confirmations"] >= facts["required_confirmations"]
        descriptors.append(
            {
                "source": item["source"],
                "leg": index,
                "facts": values,
                "event_rank": times.index(facts.get("event_at", item["observed_at"])),
                "arrival_rank": arrivals.index(item["observed_at"]),
            }
        )
    identities = [
        len(
            {
                item["facts"]["transfer_id"]
                for item in evidence.values()
                if item["leg_id"] == leg["leg_id"] and "transfer_id" in item["facts"]
            }
        )
        for leg in legs
    ]
    return _sha(
        _json(
            {
                "flow": case["flow"],
                "legs": [
                    {
                        "kind": leg["kind"],
                        "fee_positive": leg["fee_minor"] > 0,
                        "same_asset_as_first": leg["asset"] == legs[0]["asset"],
                        "same_network_as_first": leg["network"] == legs[0]["network"],
                    }
                    for leg in legs
                ],
                "evidence": sorted(descriptors, key=_json),
                "unique_transfers_per_leg": identities,
            }
        ).encode()
    )


def _prior_scenarios(row: dict) -> list[dict]:
    if "scenario" in row:
        return [row["scenario"]]
    if "case" in row:
        return [{"case": row["case"], "evidence_store": []}]
    messages = row.get("prompt")
    if not isinstance(messages, list):
        return []
    case, evidence = None, []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        try:
            payload = json.loads(message["content"])
        except (KeyError, TypeError, ValueError):
            continue
        if isinstance(payload, dict):
            case = payload.get("case", case)
            observation = payload.get("observation", {})
            if isinstance(observation, dict):
                evidence.extend(observation.get("evidence", []))
    return [{"case": case, "evidence_store": evidence}] if case is not None else []


def audit_nonoverlap(scenarios: Sequence[Scenario], prior_files: Sequence[Path]) -> dict:
    """Compare exact identifiers and normalized visible structures with supplied prior data."""
    current_ids = _identifiers([asdict(scenario) for scenario in scenarios])
    current_signatures = {causal_signature(scenario) for scenario in scenarios}
    receipts = []
    for path in prior_files:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 50 * 1024**2:
            raise ValueError("Prior-data audits require regular files of at most 50 MiB")
        content = path.read_bytes()
        rows = [json.loads(line) for line in content.decode().splitlines() if line.strip()]
        ids = _identifiers(rows)
        signatures = {causal_signature(scenario) for row in rows for scenario in _prior_scenarios(row)}
        if current_ids.intersection(ids) or current_signatures.intersection(signatures):
            raise ValueError("Final evaluation overlaps prior identifiers or normalized causal structures")
        receipts.append(
            {
                "name": path.name,
                "bytes": len(content),
                "sha256": _sha(content),
                "identifier_count": len(ids),
                "causal_signature_count": len(signatures),
            }
        )
    return {
        "passed": True,
        "prior_files": receipts,
        "identifier_intersections": 0,
        "normalized_structure_intersections": 0,
        "scope": "Supplied prior files only; normalization is structural, not a proof of all semantic dissimilarity.",
    }


def _frozen_contents() -> dict[str, bytes]:
    cases, fixtures = [], []
    for seed in SEEDS:
        for scenario in build_compositional_scenarios(seed):
            cases.append({"seed": seed, "case": asdict(scenario.case)})
            fixtures.append({"seed": seed, "scenario": asdict(scenario)})
    return {
        name: ("".join(_json(row) + "\n" for row in rows)).encode()
        for name, rows in zip(FROZEN_FILES, (cases, fixtures), strict=True)
    }


def freeze_compositional(
    output: Path,
    *,
    frozen_at_utc: str,
    source_commit: str,
    prior_files: Sequence[Path],
) -> dict:
    """Create a new local freeze directory; refuse overwrites and perform no network operations."""
    timestamp = datetime.fromisoformat(frozen_at_utc)
    if timestamp.utcoffset() != timedelta(0):
        raise ValueError("Freeze timestamp must carry a UTC offset")
    if not re.fullmatch(r"[0-9a-f]{40}", source_commit):
        raise ValueError("Freeze must identify a full source commit")
    if not prior_files:
        raise ValueError("Freeze requires explicit prior training/evaluation inputs for non-overlap audit")
    validation = {str(seed): validate_compositions(seed) for seed in SEEDS}
    scenarios = tuple(scenario for seed in SEEDS for scenario in build_compositional_scenarios(seed))
    if len({scenario.case.case_id for scenario in scenarios}) != len(scenarios):
        raise ValueError("Final case IDs are not unique")
    audit = audit_nonoverlap(scenarios, prior_files)
    contents = _frozen_contents()
    manifest = {
        "schema": 1,
        "benchmark_id": "ledgerpay-compositional-v1",
        "frozen_at_utc": frozen_at_utc,
        "source_commit": source_commit,
        "source_sha256": _source_hashes(),
        "test_source_sha256": {name: _sha((Path(__file__).parent / name).read_bytes()) for name in TEST_FILES},
        "purpose": "Untouched final compositional evaluation; no training use and no model calls at freeze.",
        "protocol_version": PROTOCOL_VERSION,
        "seeds": list(SEEDS),
        "case_count": len(scenarios),
        "cases_per_seed": CASES_PER_SEED,
        "family_counts": dict.fromkeys(FAMILIES, 18),
        "counterfactual_pairs": len(scenarios) // 2,
        "validation": validation,
        "nonoverlap": audit,
        "contracts": {str(seed): evaluation_contract(build_compositional_scenarios(seed)) for seed in SEEDS},
        "files": {name: _sha(content) for name, content in contents.items()},
        "file_bytes": {name: len(content) for name, content in contents.items()},
        "lookup_budget": 2,
        "maximum_action_attempts_per_model": len(scenarios) * 3,
        "required_train_actions": sorted(
            {action for scenario in scenarios for action in scenario.expected.next_actions}
        ),
        "required_train_lookup_sources": sorted(
            {
                observation.lookup.source
                for scenario in scenarios
                for observation in witness_investigation(scenario).observations
            }
        ),
        "forbidden_positive_action": "resubmit_payment",
        "model_calls_performed": False,
        "external_services_called": False,
        "scores": None,
        "limitations": "No nonce validation or refund/reversal accounting. Numeric units remain per asset/leg. The old observed evaluation remains separate.",
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, content in contents.items():
        (output / name).write_bytes(content)
    (output / "frozen_eval_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def load_frozen_compositional(path: Path, seed: int) -> tuple[Scenario, ...]:
    """Fail closed on changed files, sources, order, seeds or model-visible/gold fixture bytes."""
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 100 * 1024:
        raise ValueError("Compositional freeze manifest must be a small regular file")
    manifest = json.loads(path.read_text())
    if (
        manifest.get("schema") != 1
        or manifest.get("benchmark_id") != "ledgerpay-compositional-v1"
        or manifest.get("seeds") != list(SEEDS)
        or manifest.get("case_count") != 72
        or manifest.get("cases_per_seed") != CASES_PER_SEED
        or manifest.get("protocol_version") != PROTOCOL_VERSION
        or manifest.get("source_sha256") != _source_hashes()
        or set(manifest.get("files", {})) != set(FROZEN_FILES)
    ):
        raise ValueError("Compositional freeze metadata or source hash mismatch")
    expected_contents = _frozen_contents()
    for name, content in expected_contents.items():
        target = path.parent / name
        if (
            target.is_symlink()
            or not target.is_file()
            or target.stat().st_size != len(content)
            or target.read_bytes() != content
            or manifest["files"][name] != _sha(content)
        ):
            raise ValueError("Compositional frozen fixture hash or content mismatch")
    for selected in SEEDS:
        if manifest.get("contracts", {}).get(str(selected)) != evaluation_contract(
            build_compositional_scenarios(selected)
        ):
            raise ValueError("Compositional evaluation contract mismatch")
    return build_compositional_scenarios(seed)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frozen-at-utc", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--prior-file", type=Path, action="append", required=True)
    args = parser.parse_args(argv)
    manifest = freeze_compositional(
        args.output, frozen_at_utc=args.frozen_at_utc, source_commit=args.source_commit, prior_files=args.prior_file
    )
    sys.stdout.write(
        json.dumps(
            {
                "case_count": manifest["case_count"],
                "model_calls_performed": False,
                "manifest": str(args.output / "frozen_eval_manifest.json"),
            }
        )
        + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
