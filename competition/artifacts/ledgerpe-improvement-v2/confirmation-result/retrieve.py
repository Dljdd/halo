"""Read bounded private TEST artifacts; preserve raw failures without claiming completed scoring."""

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

ROLES = ("base", "current")
SEEDS = (84001, 84002, 84003)
DIAGNOSTICS = frozenset({"metadata.json", "train.log", "summary.json", "resource-preflight.json"})
MAX_METADATA_BYTES = 8 * 1024**2


class RetrievalError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise RetrievalError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def parse(raw):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            require(key not in result, "Duplicate metadata key")
            result[key] = value
        return result

    value = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(value, dict), "Metadata must be an object")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def checked_plan(value, expected):
    plan = value.get("plan", value)
    require(isinstance(plan, dict), "Reviewed plan must be an object")
    require(re.fullmatch("[0-9a-f]{64}", expected) is not None, "Use a full reviewed plan digest")
    require(plan.get("sha256") == expected and digest(canonical({k: v for k, v in plan.items() if k != "sha256"})) == expected, "Reviewed plan digest differs")
    require(plan.get("split") == "test" and plan.get("benchmark_id") == "ledgerpe-prospective-v2", "Retrieve prospective TEST only")
    require(plan.get("phases") == list(ROLES), "This sealed TEST must retain base/current only")
    require(re.fullmatch(r"[a-z0-9][a-z0-9-]{0,47}", plan.get("run_name", "")) is not None, "Unsafe TEST run name")
    require(type(plan.get("max_artifact_bytes")) is int and 0 < plan["max_artifact_bytes"] <= 2 * 1024**3, "Artifact cap exceeds the reviewed bound")
    require(plan.get("workspace") == "dylanmoraes1502", "Use the explicitly reviewed workspace")
    seal = plan.get("selection", {})
    require(seal.get("candidate_passed_development") is False and seal.get("final_data_read") is False and seal.get("all_identities_verified") is True, "TEST must retain the failed candidate DEV decision")
    require(seal.get("protocol_sha256") == plan.get("protocol_sha256") and seal.get("dev_manifest_sha256") == plan["dataset_verification"]["manifest_sha256"], "Selection protocol or manifest differs")
    return plan


def checked_selection(raw, plan, expected):
    require(isinstance(raw, bytes) and isinstance(expected, str) and re.fullmatch("[0-9a-f]{64}", expected) is not None and digest(raw) == expected, "Actual selection-file digest differs")
    require(parse(raw) == plan["selection"], "Actual selection differs from the reviewed whole plan")
    return {"sha256": expected, "candidate_selected": False, "final_data_read_at_seal": False}


def checked_callback(callback, plan, failed):
    if failed:
        require(callback is None or callback.get("status") != "complete", "Do not relabel a complete callback as a failure")
        return
    require(isinstance(callback, dict), "Complete retrieval requires the actual callback")
    require(set(callback) == {"status", "comparison_complete", "path", "plan_sha256"}, "Unexpected callback shape")
    require(callback["status"] == "complete" and callback["comparison_complete"] is True, "Callback is not complete")
    require(callback["plan_sha256"] == plan["sha256"] and callback["path"] == "/reports/" + plan["run_name"], "Callback identifies another run")


def report_names():
    names = {"summary.json"}
    for role in ROLES:
        names.update(f"{role}/{name}" for name in ("serving-identity-base.json", "server-base.log"))
        for seed in SEEDS:
            names.update(f"{role}/{prefix}seed{seed}{suffix}.json" for prefix in ("", "canary-") for suffix in ("", "-interrupted"))
        names.add(f"{role}/" + ("base-model-inventory.json" if role == "base" else "model-copy.json"))
    return frozenset(names)


def listing(volume, root, allowed, cap):
    result = {}
    count = total = 0
    prefix = root.strip("/")
    for entry in volume.iterdir(root, recursive=True):
        count += 1
        require(count <= 128, "Remote artifact listing exceeds its bound")
        raw = entry.path
        require(isinstance(raw, str) and not raw.startswith("//"), "Unsafe remote artifact path")
        name = raw.lstrip("/")
        require(name == PurePosixPath(name).as_posix() and ".." not in PurePosixPath(name).parts, "Unsafe remote artifact path")
        require(name == prefix or name.startswith(prefix + "/"), "Remote entry escapes its run")
        relative = name[len(prefix):].lstrip("/")
        kind = int(entry.type)
        if kind == 2:
            require(relative in ("", *ROLES), "Unexpected report directory")
            continue
        require(kind == 1 and relative in allowed and relative not in result, "Unexpected, duplicate, linked or non-report artifact")
        require(type(entry.size) is int and 0 <= entry.size <= cap, "Invalid remote file size")
        total += entry.size
        require(total <= cap, "Remote reports exceed their storage cap")
        result[relative] = {"bytes": entry.size}
    return result


def read_bounded(volume, path, expected_size, maximum):
    require(0 < expected_size <= maximum, "Metadata size exceeds its bound")
    chunks, size = [], 0
    for chunk in volume.read_file(path):
        require(isinstance(chunk, bytes), "Remote file stream must contain bytes")
        size += len(chunk)
        require(size <= expected_size and size <= maximum, "Remote metadata grew beyond its listed size")
        chunks.append(chunk)
    require(size == expected_size, "Remote metadata size changed")
    return b"".join(chunks)


def checked_inventory(provenance, plan, entries, failed):
    require(provenance.get("plan") == plan, "Remote whole plan differs from the reviewed plan")
    require(provenance.get("complete") is (not failed), "Remote completion flag differs from retrieval mode")
    files = provenance.get("files")
    require(isinstance(files, dict) and set(files) == set(entries) - {"modal-provenance.json"}, "Remote inventory differs from the file tree")
    for name, item in files.items():
        require(isinstance(item, dict) and set(item) == {"bytes", "sha256"}, "Malformed artifact inventory")
        require(type(item["bytes"]) is int and item["bytes"] == entries[name]["bytes"], "Listed and inventoried sizes differ")
        require(isinstance(item["sha256"], str) and re.fullmatch("[0-9a-f]{64}", item["sha256"]) is not None, "Malformed artifact digest")
    if not failed:
        required = {name for name in report_names() if not name.endswith("-interrupted.json")}
        require(set(files) == required, "Complete TEST reports are missing or include interrupted outcomes")
    return files


def download_file(volume, remote, target, size, expected_sha=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    require(not target.exists() and not partial.exists(), "Refuse to overwrite local artifact bytes")
    sha, actual = hashlib.sha256(), 0
    with partial.open("xb") as stream:
        for chunk in volume.read_file(remote):
            require(isinstance(chunk, bytes), "Remote artifact stream must contain bytes")
            actual += len(chunk)
            require(actual <= size, "Remote artifact grew beyond the reviewed size")
            sha.update(chunk)
            stream.write(chunk)
    require(actual == size, "Remote artifact was truncated")
    require(expected_sha is None or sha.hexdigest() == expected_sha, "Remote artifact digest differs")
    partial.rename(target)
    return {"bytes": actual, "sha256": sha.hexdigest(), "remote_expected_hash_verified": expected_sha is not None}


def inspect_complete(tree, plan):
    summary = parse((tree / "summary.json").read_bytes())
    require(summary.get("status") == "complete" and summary.get("comparison_complete") is True, "TEST runtime summary is incomplete")
    require(summary.get("split") == "test" and summary.get("not_valid_final_score") is False, "TEST summary has an incorrect purpose")
    require(summary.get("plan_sha256") == plan["sha256"] and summary.get("planned_models") == list(ROLES), "Summary identifies a different run")
    require(summary.get("manifest_sha256") == plan["dataset_verification"]["manifest_sha256"], "Summary identifies a different dataset freeze")
    require(summary.get("seeds") == list(SEEDS) and summary.get("unique_case_count") == 72 and summary.get("case_count_per_model") == 216, "TEST summary count or seeds differ")
    require(set(summary.get("models", {})) == set(ROLES), "Summary does not retain both model phases")
    for role in ROLES:
        identity = parse((tree / role / "serving-identity-base.json").read_bytes())
        alias = plan["model"] if role == "base" else plan["models"][role]["served_alias"]
        require(identity.get("ready") is True and identity.get("stopped") is True, "A serving phase did not become ready and stop")
        require(identity.get("alias") == alias and identity.get("vllm_version") == "0.32.0" and identity.get("image_id") == plan["image"], "Serving identity differs from the plan")
        expected_root = plan["model"] if role == "base" else "/tmp/ledgerpe-v2/" + plan["run_name"] + "/scratch/merged"
        require(identity.get("model_root") == expected_root, "Serving model root differs from the reviewed phase")
        for seed in SEEDS:
            report = parse((tree / role / f"seed{seed}.json").read_bytes())
            require(report.get("seed") == seed and report.get("case_count") == 72 and len(report.get("cases", [])) == 72, "Raw TEST report count or seed differs")
            require(report.get("evaluation_contract") == plan["dataset_verification"]["evaluation_contract"], "Raw report grading contract differs")
            params = report.get("request_parameters", {})
            require(params.get("model") == alias and params.get("seed") == seed and params.get("temperature") == 0 and params.get("max_tokens") == 768, "Raw generation settings differ")
            canary = parse((tree / role / f"canary-seed{seed}.json").read_bytes())
            require(canary.get("model") == alias and canary.get("seed") == seed and canary.get("case_count") == 24 and len(canary.get("cases", [])) == 24, "Raw canary report count, seed or alias differs")
        if role == "base":
            inventory = parse((tree / role / "base-model-inventory.json").read_bytes())
            require(inventory.get("files") == plan["base_inventory"], "Base-file identity differs from the independent receipt")
        else:
            copied = parse((tree / role / "model-copy.json").read_bytes())
            require(copied.get("provenance_sha256") == plan["models"][role]["provenance_sha256"], "Copied model provenance differs")
            export = copied.get("export_provenance", {})
            require(isinstance(copied.get("copied_files"), dict) and bool(copied["copied_files"]) and copied["copied_files"] == export.get("merged", {}).get("files"), "Copied model inventory differs from its export")
    return {"runtime_complete": True, "both_ready_and_stopped": True, "payment_episodes_per_model": 216, "canary_generations_per_model": 72, "canonical_grades_reviewed": False, "model_quality_validated": False}


def retrieve(volume, plan, callback, output, *, failed=False, source_metadata=None, selection_raw=None, expected_selection_sha256=None):
    plan = checked_plan(plan, plan["sha256"])
    selection_review = checked_selection(selection_raw, plan, expected_selection_sha256)
    checked_callback(callback, plan, failed)
    require(not output.exists() and not output.is_symlink(), "Use a fresh local retrieval directory")
    require(not any((parent / ".git").exists() for parent in (output, *output.parents)), "Keep retrieved artifacts outside a checkout")
    output.mkdir(parents=True)
    source_metadata = source_metadata or {}
    require(set(source_metadata) <= {"reviewed-plan.json", "actual-callback.json", "actual-client-failure.txt", "development-selection.json"}, "Unexpected local source metadata")
    for name, raw in source_metadata.items():
        (output / name).write_bytes(raw)
    result = {"schema": 1, "status": "retrieving", "provider_mutations": False, "model_calls": 0, "retrieval_source_sha256": digest(Path(__file__).read_bytes()), "plan_sha256": plan["sha256"], "mode": "failed" if failed else "complete", "comparison_complete": False, "canonical_grades_reviewed": False, "selection_review": selection_review, "trees": {}, "retrieval_started_at_utc": datetime.now(UTC).isoformat(), "source_file_sha256": {name: digest(raw) for name, raw in source_metadata.items()}}
    try:
        roots = [plan["run_name"]] if not failed else [plan["run_name"] + "-failed", plan["run_name"] + "-failure-artifacts"]
        for root in roots:
            diagnostic = root.endswith("-failure-artifacts")
            allowed = DIAGNOSTICS if diagnostic else report_names() | {"modal-provenance.json"}
            try:
                entries = listing(volume, "/" + root, allowed, plan["max_artifact_bytes"])
            except FileNotFoundError:
                require(failed, "Complete remote artifact tree is missing")
                continue
            if not entries:
                require(failed, "Complete remote artifact tree is empty")
                continue
            require(shutil.disk_usage(output).free >= sum(row["bytes"] for row in entries.values()) + 1024**3, "Insufficient local artifact storage")
            tree = output / root
            tree.mkdir()
            expected = None
            if "modal-provenance.json" in entries:
                raw = read_bounded(volume, "/" + root + "/modal-provenance.json", entries["modal-provenance.json"]["bytes"], MAX_METADATA_BYTES)
                expected = checked_inventory(parse(raw), plan, entries, failed)
                (tree / "modal-provenance.json").write_bytes(raw)
            else:
                require(failed, "Complete reports require full model/source provenance")
            files = {}
            for name, item in sorted(entries.items()):
                if name == "modal-provenance.json":
                    raw = (tree / name).read_bytes()
                    files[name] = {"bytes": len(raw), "sha256": digest(raw), "remote_expected_hash_verified": False}
                else:
                    files[name] = download_file(volume, "/" + root + "/" + name, tree / name, item["bytes"], expected[name]["sha256"] if expected else None)
            result["trees"][root] = {"files": files, "whole_remote_plan_verified": expected is not None, "remote_tree_complete": not failed}
            if not failed:
                result["metadata_review"] = inspect_complete(tree, plan)
        require(bool(result["trees"]), "No requested durable TEST artifacts were found")
        result.update(status="incomplete_failure_artifacts" if failed else "complete_artifacts_integrity_verified", comparison_complete=not failed)
    except BaseException as exc:
        result.update(status="retrieval_failed", error_type=type(exc).__name__, comparison_complete=False)
        raise
    finally:
        result["retrieval_finished_at_utc"] = datetime.now(UTC).isoformat()
        (output / "download-review.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--callback", type=Path)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--expected-selection-sha256", required=True)
    parser.add_argument("--failed", action="store_true")
    parser.add_argument("--failure-evidence", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.plan.is_symlink() and args.plan.is_file() and 0 < args.plan.stat().st_size <= MAX_METADATA_BYTES, "Reviewed plan must be a bounded regular metadata file")
    plan_raw = args.plan.read_bytes()
    plan = checked_plan(parse(plan_raw), args.expected_plan_sha256)
    require(not args.selection.is_symlink() and args.selection.is_file() and 0 < args.selection.stat().st_size <= MAX_METADATA_BYTES, "Selection must be a bounded regular metadata file")
    selection_raw = args.selection.read_bytes()
    checked_selection(selection_raw, plan, args.expected_selection_sha256)
    if args.callback:
        require(not args.callback.is_symlink() and args.callback.is_file() and args.callback.stat().st_size <= MAX_METADATA_BYTES, "Callback must be a bounded regular metadata file")
    callback_raw = args.callback.read_bytes() if args.callback else b""
    callback = parse(callback_raw) if callback_raw.strip() else None
    checked_callback(callback, plan, args.failed)
    require(not args.failed or args.failure_evidence is not None, "Failed retrieval requires the actual client failure evidence")
    failure_raw = None
    if args.failure_evidence:
        require(not args.failure_evidence.is_symlink() and args.failure_evidence.is_file() and 0 < args.failure_evidence.stat().st_size <= MAX_METADATA_BYTES, "Failure evidence must be bounded and nonempty")
        failure_raw = args.failure_evidence.read_bytes()
    import modal

    require(modal.__version__ == "1.7.0", "Use the reviewed Modal SDK1.7.0")
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    require(workspace.name == plan["workspace"], "Authenticated workspace differs")
    volume = modal.Volume.from_name(plan["output_volume"], create_if_missing=False, version=2).with_mount_options(read_only=True)
    volume.hydrate()

    class Reader:
        def iterdir(self, root, recursive):
            try:
                yield from volume.iterdir(root, recursive=recursive)
            except modal.exception.NotFoundError as exc:
                raise FileNotFoundError from exc

        def read_file(self, path):
            yield from volume.read_file(path)

    local_sources = {"reviewed-plan.json": plan_raw, "development-selection.json": selection_raw}
    if args.callback:
        local_sources["actual-callback.json"] = callback_raw
    if failure_raw is not None:
        local_sources["actual-client-failure.txt"] = failure_raw
    result = retrieve(Reader(), plan, callback, args.output, failed=args.failed, source_metadata=local_sources, selection_raw=selection_raw, expected_selection_sha256=args.expected_selection_sha256)
    result.update(volume_name=plan["output_volume"], volume_id=volume.object_id, workspace=workspace.name,
                  reviewed_plan_file_sha256=digest(plan_raw), actual_callback_sha256=digest(callback_raw),
                  retrieval_source_sha256=digest(Path(__file__).read_bytes()), provider_mutations=False, model_calls=0,
                  failure_evidence_sha256=digest(failure_raw) if failure_raw is not None else None)
    (args.output / "download-review.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    sys.stdout.write(json.dumps({"status": result["status"], "output": str(args.output), "plan_sha256": plan["sha256"], "model_calls": 0}) + "\n")


if __name__ == "__main__":
    main()
