"""Bind fresh read-only Modal observations to persistent participant billing confirmations."""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

METHOD = "participant_confirmed_limits_plus_modal_api_usage"
SCOPE = "fresh API identity, usage and storage-charge observations; limits and grant remain participant-confirmed, not API-verified"
GIB = 1024**3
FREE_ALLOWANCE_BYTES = 1024 * GIB
PROVENANCE_KEYS = frozenset({"provenance_file", "provenance_sha256"})
PRICING_URL = "https://modal.com/pricing"
PRICING_QUOTE = "Volumes include up to 1 TiB free."
RESERVATIONS = (("pending_training", 2 * GIB), ("next_merge", 64 * GIB), ("development", 2 * GIB), ("final", 2 * GIB))


def _require(value, reason):
    if not value:
        raise ValueError(reason)


def _amount(value):
    _require(type(value) in (str, int, float), "Amounts must be finite decimal numbers")
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise ValueError("Invalid decimal amount") from None
    _require(result.is_finite() and result >= 0, "Amounts must be finite and nonnegative")
    return result


def _utc(value):
    _require(isinstance(value, str), "Observation timestamps must be UTC strings")
    parsed = datetime.fromisoformat(value)
    _require(
        parsed.tzinfo is not None and parsed.utcoffset().total_seconds() == 0, "Observation timestamps must be UTC"
    )
    return parsed


def _adjacent(parent, reference, limit):
    _require(isinstance(reference, dict) and set(reference) == {"file", "sha256"}, "Invalid provenance file reference")
    name, digest = reference["file"], reference["sha256"]
    _require(
        isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", name),
        "Provenance files must be adjacent basenames",
    )
    _require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest), "Provenance requires SHA256")
    path = parent / name
    _require(
        not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit,
        "Unsafe or oversized provenance file",
    )
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    _require(0 < len(raw) <= limit, "Provenance file grew beyond its bound")
    _require(hashlib.sha256(raw).hexdigest() == digest, "Provenance file hash mismatch")
    return raw


def storage_ledger(snapshot, reservations):
    """Compute conservative logical-file storage from complete bounded metadata listings."""
    _require(
        snapshot.get("all_environments_listed") is True and snapshot.get("all_volume_entries_listed") is True,
        "Storage metadata listing must be complete",
    )
    volumes = snapshot.get("volumes")
    _require(
        isinstance(volumes, list)
        and type(snapshot.get("volume_count")) is int
        and len(volumes) == snapshot["volume_count"],
        "Volume list count mismatch",
    )
    minimums = dict(RESERVATIONS)
    _require(
        isinstance(reservations, dict) and set(reservations) == set(minimums),
        "All prospective output reservations are required",
    )
    _require(
        all(type(reservations[name]) is int and reservations[name] >= minimum for name, minimum in minimums.items()),
        "Prospective storage caps cannot be reduced",
    )
    _require(len(volumes) <= 100, "Too many Volumes for bounded accounting")
    identities, rows, entries_count = set(), [], 0
    for volume in volumes:
        _require(
            isinstance(volume, dict) and set(volume) == {"environment", "name", "id", "entries"},
            "Invalid Volume metadata",
        )
        identity = (volume["environment"], volume["name"], volume["id"])
        _require(
            all(isinstance(value, str) and value for value in identity) and identity[2] not in identities,
            "Volume identities must be unique",
        )
        identities.add(identity[2])
        entries = volume["entries"]
        _require(isinstance(entries, list), "Volume entries must be metadata lists")
        entries_count += len(entries)
        _require(entries_count <= 5000, "Storage listing exceeds the bounded metadata budget")
        paths, size = set(), 0
        for entry in entries:
            _require(isinstance(entry, dict) and set(entry) == {"path", "type", "size"}, "Invalid file metadata")
            _require(
                isinstance(entry["path"], str) and entry["path"] not in paths, "Duplicate or invalid metadata path"
            )
            paths.add(entry["path"])
            _require(
                type(entry["type"]) is int and entry["type"] in (1, 2),
                "Unknown storage object type prevents a headroom claim",
            )
            _require(type(entry["size"]) is int and entry["size"] >= 0, "File sizes must be nonnegative integers")
            size += entry["size"]
        rows.append(
            {
                "environment": identity[0],
                "name": identity[1],
                "id": identity[2],
                "entries": len(entries),
                "upper_bound_bytes": size,
            }
        )
    rows.sort(key=lambda item: (item["environment"], item["name"], item["id"]))
    used = sum(row["upper_bound_bytes"] for row in rows)
    headroom = FREE_ALLOWANCE_BYTES - used - sum(reservations.values())
    _require(headroom >= 0, "Known storage and reservations exceed the free allowance")
    return {
        "schema": 1,
        "volumes": rows,
        "observed_bytes_upper_bound": used,
        "reservations": reservations,
        "free_allowance_bytes": FREE_ALLOWANCE_BYTES,
        "conservative_headroom_bytes": headroom,
    }


def validate_mixed_evidence(record, path, workspace):
    """Validate source provenance offline after the unchanged shared numeric/freshness guards."""
    parent = path.parent
    raw = _adjacent(parent, {"file": record["provenance_file"], "sha256": record["provenance_sha256"]}, 65536)
    receipt = json.loads(raw)
    keys = {
        "schema",
        "method",
        "workspace",
        "observed_at_utc",
        "snapshot",
        "collector",
        "pricing",
        "ledger",
        "participant_confirmations",
        "pending_usage_reserve_usd",
        "billing_fields_sha256",
        "credit_accounting_period_start_utc",
    }
    _require(
        isinstance(receipt, dict)
        and set(receipt) == keys
        and type(receipt["schema"]) is int
        and receipt["schema"] == 1
        and receipt["method"] == METHOD
        and receipt["workspace"] == workspace,
        "Invalid mixed provenance receipt",
    )
    fields = {key: value for key, value in record.items() if key not in PROVENANCE_KEYS}
    _require(
        hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        == receipt["billing_fields_sha256"],
        "Billing fields differ from the provenance receipt",
    )
    snapshot = json.loads(_adjacent(parent, receipt["snapshot"], 4 * 1024**2))
    _require(isinstance(snapshot, dict), "API snapshot must be an object")
    collector = _adjacent(parent, receipt["collector"], 65536)
    _require(
        hashlib.sha256(collector).hexdigest() == hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "Collector must match the approved billing provenance source",
    )
    _require(
        snapshot.get("collector_sha256") == hashlib.sha256(collector).hexdigest(), "Snapshot collector hash mismatch"
    )
    _require(
        snapshot.get("schema") == 1
        and type(snapshot.get("schema")) is int
        and snapshot.get("purpose") == "read_only_account_readiness"
        and snapshot.get("workspace") == workspace
        and snapshot.get("expected_workspace") == workspace
        and snapshot.get("workspace_matches_expected") is True
        and snapshot.get("jobs_started") is False,
        "Snapshot must verify the explicit read-only workspace",
    )
    _require(
        snapshot.get("spend_limit_api_checked") is False and snapshot.get("credit_expiry_checked") is False,
        "SDK snapshot cannot claim billing-limit or expiry verification",
    )
    _require(
        record["verified_at_utc"] == snapshot.get("checked_at_utc") == receipt["observed_at_utc"],
        "Freshness must refer to the actual API observation",
    )
    summary = snapshot.get("billing_summary", {})
    _require(
        isinstance(summary, dict) and isinstance(summary.get("metered_cost_breakdown"), dict),
        "Billing summary must contain charge metadata",
    )
    metered = _amount(summary.get("metered_cost"))
    _require(
        _amount(summary.get("billed_cost")) == 0
        and _amount(summary.get("metered_cost_breakdown", {}).get("Volumes")) == 0,
        "API snapshot must show zero billed and Volume charges",
    )
    _require(
        _utc(summary.get("start")) <= _utc(receipt["observed_at_utc"]) < _utc(summary.get("end")),
        "Billing summary must cover the API observation",
    )
    _require(
        _utc(receipt["credit_accounting_period_start_utc"]) == _utc(summary["start"]),
        "Credit accounting must stay in its original reviewed billing period",
    )
    confirmations = receipt["participant_confirmations"]
    _require(
        isinstance(confirmations, dict)
        and set(confirmations)
        == {"explicit_net_spend_limit_usd", "usage_limit_usd", "initial_applicable_compute_credit_usd"},
        "Missing persistent participant confirmations",
    )
    for name, confirmation in confirmations.items():
        _require(
            isinstance(confirmation, dict)
            and set(confirmation) == {"value_usd", "reference", "confirmed_at_utc"}
            and isinstance(confirmation["reference"], str)
            and bool(confirmation["reference"].strip())
            and 1 <= len(confirmation["reference"]) <= 1024,
            "Participant facts require their original source references",
        )
        if confirmation["confirmed_at_utc"] is not None:
            _require(
                _utc(confirmation["confirmed_at_utc"]) <= _utc(receipt["observed_at_utc"]),
                "Confirmation cannot postdate observation",
            )
            if name == "initial_applicable_compute_credit_usd":
                _require(
                    _utc(summary["start"]) <= _utc(confirmation["confirmed_at_utc"]),
                    "Initial credit baseline must belong to the reviewed billing period",
                )
    _require(
        _amount(confirmations["explicit_net_spend_limit_usd"]["value_usd"])
        == _amount(record["net_spend_limit_usd"])
        == 0
        and _amount(confirmations["usage_limit_usd"]["value_usd"]) == _amount(record["usage_limit_usd"]),
        "Limits differ from their persistent participant confirmations",
    )
    initial = _amount(confirmations["initial_applicable_compute_credit_usd"]["value_usd"])
    _require(
        _amount(record["usage_limit_usd"]) <= initial,
        "Whole-cycle usage cap cannot exceed the verified initial credit grant",
    )
    reserve = _amount(receipt["pending_usage_reserve_usd"])
    _require(
        reserve >= 10 and _amount(record["applicable_compute_credit_remaining_usd"]) <= initial - metered - reserve,
        "Credit lower bound must deduct full metered usage and pending reserve",
    )
    _require(_amount(record["cycle_usage_usd"]) >= metered, "Cycle usage cannot understate the fresh API total")
    pricing = receipt["pricing"]
    _require(
        isinstance(pricing, dict)
        and set(pricing) == {"url", "retrieved_at_utc", "document"}
        and pricing["url"] == PRICING_URL,
        "Free storage must cite the official pricing source",
    )
    _require(
        _utc(pricing["retrieved_at_utc"]) <= _utc(receipt["observed_at_utc"]),
        "Pricing retrieval cannot postdate observation",
    )
    _require(
        PRICING_QUOTE.encode() in _adjacent(parent, pricing["document"], 2 * 1024**2),
        "Pricing document does not establish the 1 TiB allowance",
    )
    ledger = json.loads(_adjacent(parent, receipt["ledger"], 128 * 1024))
    _require(isinstance(ledger, dict), "Storage ledger must be an object")
    expected_ledger = storage_ledger(snapshot, ledger.get("reservations"))
    _require(
        json.dumps(ledger, sort_keys=True, separators=(",", ":"))
        == json.dumps(expected_ledger, sort_keys=True, separators=(",", ":")),
        "Storage ledger differs from the complete API metadata",
    )
    _require(
        _amount(record["free_volume_storage_headroom_gib"]) * GIB <= ledger["conservative_headroom_bytes"],
        "Claimed storage headroom exceeds conservative observed storage accounting",
    )


def collect_account_snapshot(expected_workspace):
    """Read identity, billing and at most 5,000 filesystem metadata entries; never read file contents."""
    import modal  # noqa: PLC0415 -- invoked only by the explicit read-only collector command.
    from modal.environments import Environment  # noqa: PLC0415

    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    _require(
        workspace.name == expected_workspace, "Authenticated workspace differs from the explicitly expected workspace"
    )
    now = datetime.now(UTC)
    environments = Environment.objects.list()
    _require(len(environments) <= 100, "Too many environments for bounded account inspection")
    volumes, entries_seen = [], 0
    for environment in environments:
        listed = modal.Volume.objects.list(environment_name=environment.name, max_objects=101)
        _require(len(listed) <= 100, "Too many Volumes for bounded account inspection")
        for volume in listed:
            entries = []
            for entry in volume.iterdir("/", recursive=True):
                entries_seen += 1
                _require(entries_seen <= 5000, "File metadata listing exceeded 5,000 entries")
                entries.append({"path": entry.path, "type": int(entry.type), "size": entry.size})
            volumes.append(
                {"environment": environment.name, "name": volume.name, "id": volume.object_id, "entries": entries}
            )
            _require(len(volumes) <= 100, "Too many total Volumes for bounded account inspection")
    summary = asdict(workspace.billing.summary(now.strftime("%Y-%m")))
    return {
        "schema": 1,
        "purpose": "read_only_account_readiness",
        "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "workspace": workspace.name,
        "expected_workspace": expected_workspace,
        "workspace_matches_expected": True,
        "checked_at_utc": datetime.now(UTC).isoformat(),
        "billing_summary": summary,
        "environment_count": len(environments),
        "volume_count": len(volumes),
        "volumes": volumes,
        "all_environments_listed": True,
        "all_volume_entries_listed": True,
        "jobs_started": False,
        "spend_limit_api_checked": False,
        "credit_expiry_checked": False,
        "modal_version": modal.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["collect"])
    parser.add_argument("--workspace", required=True)
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(collect_account_snapshot(args.workspace), default=str, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
