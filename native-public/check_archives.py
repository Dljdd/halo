"""Exercise exact historical extraction and archive tamper/path-boundary rejection."""

import io
import json
import sys
import tempfile
import warnings
import zipfile
from pathlib import Path

from archives import HISTORICAL_PUBLIC42, NATIVE_REFERENCE, SourceArchive, pin


def packed(files):
    output = io.BytesIO()
    with (
        warnings.catch_warnings(record=True),
        zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive,
    ):
        for name, raw in files:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100444 << 16
            archive.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    return output.getvalue()


def fixture(root, name, payloads, expected=None):
    folder = root / name
    folder.mkdir()
    path = folder / "source.zip"
    raw = packed(payloads)
    path.write_bytes(raw)
    expected = dict(payloads) if expected is None else expected
    descriptor = {
        "schema": 1,
        "purpose": "Fictional archive boundary test, never native evidence",
        "historical_only": True,
        "active_runtime_code": False,
        "archive": {"name": path.name, **pin(raw)},
        "files": {key: pin(value) for key, value in expected.items()},
        "file_count": len(expected),
        "total_uncompressed_bytes": sum(len(value) for value in expected.values()),
    }
    inventory = folder / "source.inventory.json"
    inventory.write_text(json.dumps(descriptor, indent=2, sort_keys=True) + "\n")
    expected_descriptor = pin(inventory.read_bytes())
    return SourceArchive(path, inventory, expected_descriptor["bytes"], expected_descriptor["sha256"])


def rejected(archive, label):
    try:
        archive.verified_files()
    except ValueError:
        return label
    raise AssertionError(label + " was admitted")


def main():
    checks = {}
    with tempfile.TemporaryDirectory(prefix="ledgerpe-archive-check-") as temporary:
        root = Path(temporary)
        for label, archive in (("public42", HISTORICAL_PUBLIC42), ("native", NATIVE_REFERENCE)):
            files = archive.verified_files()
            extracted = archive.extract(root / label)
            actual = {
                path.relative_to(extracted).as_posix(): path.read_bytes()
                for path in extracted.rglob("*")
                if path.is_file()
            }
            assert actual == files
            checks[label + "_complete_external_extraction_matches_all_pins"] = True
            assert packed(sorted(files.items())) == archive.path.read_bytes()
            checks[label + "_ZIP_rebuild_is_byte_deterministic"] = True
        changed_zip = fixture(root, "changed-zip", [("source.py", b"value = 1\n")])
        raw = bytearray(changed_zip.path.read_bytes())
        raw[-1] ^= 1
        changed_zip.path.write_bytes(raw)
        checks[rejected(changed_zip, "tampered_archive_hash_rejected")] = True
        changed_descriptor = fixture(root, "changed-descriptor", [("source.py", b"value = 1\n")])
        changed_descriptor.inventory.write_bytes(changed_descriptor.inventory.read_bytes() + b" ")
        checks[rejected(changed_descriptor, "tampered_descriptor_external_pin_rejected")] = True
        changed_member = fixture(
            root,
            "changed-member",
            [("source.py", b"value = 2\n")],
            expected={"source.py": b"value = 1\n"},
        )
        checks[rejected(changed_member, "changed_member_with_matching_ZIP_pin_rejected")] = True
        extra = fixture(
            root,
            "extra-member",
            [("source.py", b"value = 1\n"), ("extra.py", b"value = 2\n")],
            expected={"source.py": b"value = 1\n"},
        )
        checks[rejected(extra, "unexpected_member_closed_roster_rejected")] = True
        duplicate = fixture(root, "duplicate-member", [("source.py", b"same\n"), ("source.py", b"same\n")])
        checks[rejected(duplicate, "duplicate_member_rejected")] = True
        traversal = fixture(root, "traversal-member", [("../escape.py", b"value = 1\n")])
        checks[rejected(traversal, "path_traversal_member_rejected")] = True
    result = {
        "status": "HISTORICAL_ARCHIVE_BOUNDARY_CHECKS_PASSED_NOT_NATIVE_EVIDENCE",
        "checks": checks,
        "native_imports": 0,
        "model_calls": 0,
        "provider_calls": 0,
        "historical_archives_used_by_active_evaluation": False,
    }
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
