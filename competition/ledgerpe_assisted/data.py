"""Strict split-scoped loading of separately frozen assisted evaluation cases."""

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from competition.ledgerpay.protocol import PROTOCOL_VERSION
from competition.ledgerpe_evaluation.data import decode_scenario, scenario_contract

BENCHMARK = "ledgerpe-evidence-curriculum-v1"
COUNTS = {"dev": 48, "test": 96}
REQUIRED = {"dev": 36, "test": 72}
LEGS = {"dev": 3, "test": 4}
SEEDS = {"dev": (500001,), "test": (501001, 501002, 501003)}
SUBJECTS = (
    "world_religions",
    "econometrics",
    "high_school_computer_science",
    "high_school_psychology",
    "machine_learning",
    "philosophy",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, default=sorted, allow_nan=False).encode()


def read_json(raw):
    def unique(pairs):
        value = {}
        for key, item in pairs:
            require(key not in value, "Duplicate frozen JSON field")
            value[key] = item
        return value

    def invalid(_):
        raise ValueError("Nonfinite frozen JSON constant")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=invalid)


def read_file(root, entry):
    require(isinstance(entry, dict) and set(entry) == {"name", "bytes", "sha256"}, "Unknown frozen file descriptor")
    name = entry["name"]
    require(
        isinstance(name, str)
        and not Path(name).is_absolute()
        and all(not part.startswith(".") for part in Path(name).parts),
        "Unsafe frozen file name",
    )
    path = root
    for part in Path(name).parts:
        path /= part
        require(not path.is_symlink(), "Frozen descendants cannot be links")
    require(type(entry["bytes"]) is int and 0 < entry["bytes"] <= 8 * 1024**2, "Frozen file exceeds its cap")
    require(
        path.is_file() and path.resolve().is_relative_to(root.resolve()) and path.stat().st_size == entry["bytes"],
        "Frozen file is missing or resized",
    )
    raw = path.read_bytes()
    require(len(raw) == entry["bytes"] and digest(raw) == entry["sha256"], "Frozen file bytes changed")
    return raw


def read_manifest(path):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 256 * 1024,
        "Expected a bounded regular manifest",
    )
    manifest = read_json(path.read_bytes())
    require(
        type(manifest.get("schema")) is int and manifest["schema"] == 1 and manifest.get("benchmark_id") == BENCHMARK,
        "Unknown assisted data manifest",
    )
    require(
        manifest.get("protocol_version") == PROTOCOL_VERSION
        and type(manifest["protocol_version"]) is int
        and type(manifest.get("canary_question_count")) is int
        and manifest["canary_question_count"] == 48,
        "Frozen protocol or canary geometry differs",
    )
    require(set(manifest.get("splits", {})) == set(COUNTS), "Both split descriptors are required")
    expected = {f"{split}/{kind}.jsonl" for split in COUNTS for kind in ("cases", "fixtures")} | {
        "regression/questions.jsonl",
        "regression/manifest.json",
    }
    require(set(manifest.get("files", {})) == expected, "Frozen file roster differs")
    require(
        all(isinstance(row, dict) and row.get("name") == name for name, row in manifest["files"].items()),
        "Frozen descriptor names cannot alias another split",
    )
    pins = manifest.get("runtime_source_sha256", {})
    required = {
        "competition/ledgerpay/" + name + ".py"
        for name in ("domain", "protocol", "evaluation", "investigation", "arithmetic_features", "arithmetic_prompt")
    } | {"competition/ledgerpe_assisted/cases.py"}
    require(isinstance(pins, dict) and required <= set(pins), "Frozen source contract is incomplete")
    source_root = Path(__file__).parents[2]
    for name, pin in pins.items():
        require(
            isinstance(name, str)
            and name.startswith(
                (
                    "competition/ledgerpay/",
                    "competition/ledgerpe_evaluation/",
                    "competition/ledgerpe_assisted/",
                    "competition/ledgerpe_curriculum/",
                )
            )
            and name.endswith(".py")
            and all(not part.startswith(".") for part in Path(name).parts),
            "Unsafe frozen source path",
        )
        target = source_root / name
        require(
            not target.is_symlink()
            and target.is_file()
            and target.resolve().is_relative_to(source_root.resolve())
            and digest(target.read_bytes()) == pin,
            "Frozen source bytes changed",
        )
    return manifest


def load_split(path, split):
    """Read only the selected case/fixture pair; TEST admission belongs to the runtime/controller."""
    require(split in COUNTS, "Split must be dev or test")
    manifest = read_manifest(path)
    entry = manifest["splits"][split]
    require(
        all(
            type(entry.get(key)) is int and entry[key] == value
            for key, value in (
                ("case_count", COUNTS[split]),
                ("leg_count", LEGS[split]),
                ("required_settlement_count", REQUIRED[split]),
            )
        ),
        "Frozen split counts or scalar types differ",
    )
    require(
        entry.get("inference_seeds") == list(SEEDS[split])
        and all(type(seed) is int for seed in entry["inference_seeds"]),
        "Frozen inference seeds differ",
    )
    require(
        entry.get("cases") == f"{split}/cases.jsonl" and entry.get("fixtures") == f"{split}/fixtures.jsonl",
        "Split file references differ",
    )
    cases = [read_json(line) for line in read_file(path.parent, manifest["files"][entry["cases"]]).splitlines()]
    fixtures = [read_json(line) for line in read_file(path.parent, manifest["files"][entry["fixtures"]]).splitlines()]
    require(len(cases) == len(fixtures) == COUNTS[split], "Frozen split is incomplete")
    rows = tuple(decode_scenario(row) for row in fixtures)
    for visible, fixture, row in zip(cases, fixtures, rows, strict=True):
        require(
            canonical(visible) == canonical(asdict(row.case)) and canonical(fixture) == canonical(asdict(row)),
            "Visible case or typed fixture roundtrip differs",
        )
        require(
            len(row.case.legs) == LEGS[split] and len(row.case.visible_records) == 2 and row.case.lookup_budget == 2,
            "Case material-leg or lookup geometry differs",
        )
        require(
            all(
                isinstance(value, str) and value
                for value in (
                    row.case.case_id,
                    row.case.order_id,
                    *(leg.leg_id for leg in row.case.legs),
                    *row.expected.required_evidence,
                )
            ),
            "Visible identities and expected citations must be strings",
        )
        require(
            all(
                isinstance(item.evidence_id, str)
                and item.evidence_id
                and isinstance(item.record_id, str)
                and item.record_id
                and isinstance(item.leg_id, str)
                and item.leg_id
                and isinstance(item.facts, dict)
                and all(isinstance(key, str) and type(value) in (str, int, bool) for key, value in item.facts.items())
                for item in (*row.case.initial_evidence, *row.evidence_store)
            ),
            "Evidence scalar fields differ from the domain contract",
        )
    ids = [row.case.case_id for row in rows]
    required_ids = [row.case.case_id for row in rows if row.expected.settlements]
    require(
        len(set(ids)) == len(ids) and len(required_ids) == REQUIRED[split],
        "Case identity or required-money count differs",
    )
    require(
        digest(canonical(ids)) == entry["case_ids_sha256"]
        and digest(canonical(required_ids)) == entry["required_case_ids_sha256"],
        "Ordered case or money-mask digest differs",
    )
    return rows


def split_contract(path, split):
    return scenario_contract(load_split(path, split))


def load_canary(path):
    manifest = read_manifest(path)
    rows = [
        read_json(line)
        for line in read_file(path.parent, manifest["files"]["regression/questions.jsonl"]).splitlines()
    ]
    provenance = read_json(read_file(path.parent, manifest["files"]["regression/manifest.json"]))
    require(
        len(rows) == 48
        and len({row.get("id") for row in rows}) == 48
        and provenance.get("question_count") == 48
        and provenance.get("subjects") == list(SUBJECTS)
        and provenance.get("questions_per_subject") == 8
        and provenance.get("answer_index_base") == 0,
        "Canary provenance or geometry differs",
    )
    subjects = Counter()
    for row in rows:
        require(
            set(row) == {"id", "question", "choices", "answer"}
            and isinstance(row["id"], str)
            and isinstance(row["question"], str)
            and row["question"].strip()
            and isinstance(row["choices"], list)
            and len(row["choices"]) == 4
            and all(isinstance(choice, str) and choice.strip() for choice in row["choices"])
            and type(row["answer"]) is int
            and row["answer"] in range(4),
            "Malformed four-choice canary row",
        )
        matched = re.fullmatch(r"cais/mmlu:([^:]+):test:[0-9]{5}", row["id"])
        require(matched is not None and matched[1] in SUBJECTS, "Canary subject identity differs")
        subjects[matched[1]] += 1
    require(subjects == Counter({subject: 8 for subject in SUBJECTS}), "Canary subject counts differ")
    return rows


def verify_split_bundle(path, split):
    manifest = read_manifest(path)
    rows = load_split(path, split)
    entry = manifest["splits"][split]
    names = {entry["cases"], entry["fixtures"]}
    if split == "test":
        names |= {"regression/questions.jsonl", "regression/manifest.json"}
        load_canary(path)
    selected = {name: manifest["files"][name] for name in sorted(names)}
    return {
        "schema": 1,
        "verified": True,
        "benchmark_id": BENCHMARK,
        "split": split,
        "manifest_sha256": digest(path.read_bytes()),
        "case_count": len(rows),
        "required_settlement_count": REQUIRED[split],
        "inference_seeds": list(SEEDS[split]),
        "canary_question_count": 48 if split == "test" else 0,
        "case_ids_sha256": entry["case_ids_sha256"],
        "required_case_ids_sha256": entry["required_case_ids_sha256"],
        "evaluation_contract": scenario_contract(rows),
        "selected_files": selected,
        "files": selected,
    }
