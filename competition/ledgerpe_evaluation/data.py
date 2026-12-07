"""Validate and load sealed prospective payment cases without regenerating gold."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.domain import (
    Case,
    Disposition,
    Evidence,
    Expected,
    Flow,
    Leg,
    Lookup,
    NextAction,
    Scenario,
    Settlement,
    Source,
)
from competition.ledgerpay.investigation import InvestigationSession
from competition.ledgerpay.protocol import PROTOCOL_VERSION

BENCHMARK = "ledgerpe-prospective-v2"
COUNTS = {"dev": 36, "test": 72}
SEEDS = {"dev": (83001,), "test": (84001, 84002, 84003)}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _json(raw: bytes):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate JSON key")
            value[key] = item
        return value

    return json.loads(raw, object_pairs_hook=unique)


def _file(root: Path, entry: dict) -> bytes:
    name = entry["name"]
    if not isinstance(name, str) or Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("Frozen file must be a relative descendant")
    path = root / name
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Frozen file must be regular and contained")
    if type(entry["bytes"]) is not int or not 0 <= entry["bytes"] <= 4 * 1024**2:
        raise ValueError("Frozen file exceeds its byte bound")
    raw = path.read_bytes()
    if len(raw) != entry["bytes"] or digest(raw) != entry["sha256"]:
        raise ValueError("Frozen bytes differ from sealed identity")
    return raw


def _evidence(row: dict) -> Evidence:
    return Evidence(
        row["evidence_id"], Source(row["source"]), row["record_id"], row["leg_id"], row["observed_at"], row["facts"]
    )


def decode_scenario(row: dict) -> Scenario:
    """Decode the existing typed domain; perform no semantic correction."""
    if set(row) != {"family", "case", "evidence_store", "expected"}:
        raise ValueError("Scenario fixture fields differ from the frozen domain")
    value = row["case"]
    case = Case(
        value["case_id"],
        Flow(value["flow"]),
        value["as_of"],
        value["order_id"],
        tuple(Leg(**item) for item in value["legs"]),
        tuple(_evidence(item) for item in value["initial_evidence"]),
        tuple(Lookup(Source(item["source"]), item["record_id"]) for item in value["visible_records"]),
        value["lookup_budget"],
    )
    expected = row["expected"]
    result = Scenario(
        row["family"],
        case,
        tuple(_evidence(item) for item in row["evidence_store"]),
        Expected(
            Disposition(expected["disposition"]),
            frozenset(NextAction(item) for item in expected["next_actions"]),
            frozenset(expected["required_evidence"]),
            frozenset(NextAction(item) for item in expected["forbidden_actions"]),
            tuple(Settlement(**item) for item in expected["settlements"]),
        ),
    )
    if type(case.as_of) is not int or type(case.lookup_budget) is not int or case.lookup_budget != 2:
        raise ValueError("Prospective cases require an integer cutoff and two-lookup budget")
    if len({leg.leg_id for leg in case.legs}) != len(case.legs) or len(set(case.visible_records)) != len(
        case.visible_records
    ):
        raise ValueError("Case legs and disclosed records must be unique")
    if any(type(item.observed_at) is not int for item in (*case.initial_evidence, *result.evidence_store)):
        raise ValueError("Evidence timestamps must be integers")
    InvestigationSession(result)
    return result


def scenario_contract(scenarios: tuple[Scenario, ...]) -> dict:
    serialized = json.dumps([asdict(row) for row in scenarios], sort_keys=True, default=sorted)
    root = Path(__file__).parents[1] / "ledgerpay"
    return {
        "protocol_version": PROTOCOL_VERSION,
        "scenarios_sha256": digest(serialized.encode()),
        **{
            f"{name}_sha256": digest((root / f"{name}.py").read_bytes())
            for name in ("evaluation", "protocol", "domain", "investigation")
        },
    }


def _manifest(path: Path) -> dict:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 256 * 1024:
        raise ValueError("Manifest must be a bounded regular file")
    result = _json(path.read_bytes())
    if (
        result.get("schema") != 1
        or result.get("benchmark_id") != BENCHMARK
        or set(result.get("splits", {})) != set(COUNTS)
    ):
        raise ValueError("Unknown prospective benchmark contract")
    if result.get("protocol_version") != PROTOCOL_VERSION:
        raise ValueError("Model protocol differs from the prospective freeze")
    source_root = Path(__file__).parents[2]
    for name, pin in result["runtime_source_sha256"].items():
        if (
            not name.startswith(("competition/ledgerpay/", "competition/ledgerpe_evaluation/"))
            or ".." in Path(name).parts
        ):
            raise ValueError("Unexpected source pin path")
        if digest((source_root / name).read_bytes()) != pin:
            raise ValueError("Frozen runtime source changed")
    return result


def load_split(path: Path, split: str) -> tuple[Scenario, ...]:
    """Load one complete ordered split with unchanged source and grader contracts."""
    if split not in COUNTS:
        raise ValueError("Split must be dev or test")
    manifest = _manifest(path)
    entry = manifest["splits"][split]
    if entry["case_count"] != COUNTS[split] or entry["inference_seeds"] != list(SEEDS[split]):
        raise ValueError("Frozen split counts or inference seeds changed")
    raw_cases = _file(path.parent, entry["cases"])
    raw_fixtures = _file(path.parent, entry["fixtures"])
    cases = [_json(line) for line in raw_cases.splitlines() if line]
    fixtures = [_json(line) for line in raw_fixtures.splitlines() if line]
    if len(cases) != COUNTS[split] or len(fixtures) != COUNTS[split]:
        raise ValueError("Frozen split is incomplete")
    rows = tuple(decode_scenario(row) for row in fixtures)
    if any(
        set(case) != {"case"}
        or json.dumps(case["case"], sort_keys=True) != json.dumps(asdict(row.case), sort_keys=True)
        for case, row in zip(cases, rows, strict=True)
    ):
        raise ValueError("Observable cases differ from evaluator-owned fixtures")
    if len({row.case.case_id for row in rows}) != len(rows) or scenario_contract(rows) != entry["evaluation_contract"]:
        raise ValueError("Case identities or canonical evaluation contract changed")
    return rows


def split_contract(path: Path, split: str) -> dict:
    return scenario_contract(load_split(path, split))


def verify_bundle(path: Path) -> dict:
    """Verify every sealed byte without exposing case contents in returned metadata."""
    manifest = _manifest(path)
    for split in COUNTS:
        load_split(path, split)
    for entry in manifest["files"].values():
        _file(path.parent, entry)
    load_canary(path)
    return {
        "schema": 1,
        "benchmark_id": BENCHMARK,
        "verified": True,
        "manifest_sha256": digest(path.read_bytes()),
        "case_counts": dict(COUNTS),
        "inference_seeds": {name: list(value) for name, value in SEEDS.items()},
        "canary_question_count": manifest["canary_question_count"],
        "files": manifest["files"],
    }


def load_canary(path: Path) -> list[dict]:
    """Load only the sealed project-heldout canary; never use it for candidate selection."""
    manifest = _manifest(path)
    raw = _file(path.parent, manifest["files"]["regression/questions.jsonl"])
    provenance = _json(_file(path.parent, manifest["files"]["regression/manifest.json"]))
    rows = [_json(line) for line in raw.splitlines() if line]
    if len(rows) != 24 or provenance["question_count"] != 24 or provenance["questions_sha256"] != digest(raw):
        raise ValueError("Canary count or provenance differs from the sealed questions")
    if len({row["id"] for row in rows}) != 24:
        raise ValueError("Canary identifiers must be unique")
    for row in rows:
        if (
            set(row) != {"id", "question", "choices", "answer"}
            or not isinstance(row["id"], str)
            or not row["id"]
            or not isinstance(row["question"], str)
            or not row["question"].strip()
            or not isinstance(row["choices"], list)
            or len(row["choices"]) != 4
            or any(not isinstance(choice, str) or not choice.strip() for choice in row["choices"])
            or type(row["answer"]) is not int
            or row["answer"] not in range(4)
        ):
            raise ValueError("Canary requires complete questions and zero-based integer answers")
    return rows


def verify_split_bundle(path: Path, split: str) -> dict:
    """Validate one phase without opening the other phase's cases or gold."""
    if split not in COUNTS:
        raise ValueError("Split must be dev or test")
    manifest = _manifest(path)
    rows = load_split(path, split)
    entry = manifest["splits"][split]
    names = {entry["cases"]["name"], entry["fixtures"]["name"], "execution_protocol.json"}
    canary_count = 0
    if split == "dev" and manifest.get("development_pair_count") == 18:
        names.add("dev_pairs.json")
    if split == "test":
        names.update({"test_pairs.json", "regression/questions.jsonl", "regression/manifest.json"})
        canary_count = len(load_canary(path))
    selected = {name: manifest["files"][name] for name in sorted(names)}
    for descriptor in selected.values():
        _file(path.parent, descriptor)
    return {
        "schema": 1,
        "benchmark_id": BENCHMARK,
        "verified": True,
        "split": split,
        "case_count": len(rows),
        "inference_seeds": list(SEEDS[split]),
        "manifest_sha256": digest(path.read_bytes()),
        "canary_question_count": canary_count,
        "selected_files": selected,
        "files": selected,
        "evaluation_contract": scenario_contract(rows),
    }
