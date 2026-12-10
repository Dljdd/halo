"""Closed, byte-pinned historical source archives for source-only comparisons."""

import hashlib
import io
import json
import stat
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

MAX_ARCHIVE_BYTES = 16 * 1024**2
MAX_DESCRIPTOR_BYTES = 1024**2


def pin(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def _read_regular(path, cap):
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise ValueError("Canonical regular archive input required")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    if len(raw) > cap:
        raise ValueError("Archive input exceeds its byte bound")
    return raw


@dataclass(frozen=True)
class SourceArchive:
    path: Path
    inventory: Path
    inventory_bytes: int
    inventory_sha256: str

    def verified_files(self):
        descriptor_raw = _read_regular(self.inventory, MAX_DESCRIPTOR_BYTES)
        if pin(descriptor_raw) != {"bytes": self.inventory_bytes, "sha256": self.inventory_sha256}:
            raise ValueError("Historical archive descriptor differs from its external pin")
        descriptor = json.loads(descriptor_raw)
        if (
            set(descriptor)
            != {
                "schema",
                "purpose",
                "historical_only",
                "active_runtime_code",
                "archive",
                "files",
                "file_count",
                "total_uncompressed_bytes",
            }
            or type(descriptor["schema"]) is not int
            or descriptor["schema"] != 1
            or descriptor["historical_only"] is not True
            or descriptor["active_runtime_code"] is not False
            or descriptor["archive"]["name"] != self.path.name
        ):
            raise ValueError("Closed historical-only archive descriptor required")
        expected = descriptor["files"]
        if not isinstance(expected, dict) or not expected or len(expected) != descriptor["file_count"]:
            raise ValueError("Exact nonempty historical file roster required")
        for row in expected.values():
            if (
                not isinstance(row, dict)
                or set(row) != {"bytes", "sha256"}
                or type(row["bytes"]) is not int
                or not 0 <= row["bytes"] <= MAX_ARCHIVE_BYTES
                or type(row["sha256"]) is not str
                or len(row["sha256"]) != 64
                or any(value not in "0123456789abcdef" for value in row["sha256"])
            ):
                raise ValueError("Exact bounded member descriptors required")
        if (
            sum(row["bytes"] for row in expected.values()) != descriptor["total_uncompressed_bytes"]
            or descriptor["total_uncompressed_bytes"] > MAX_ARCHIVE_BYTES
        ):
            raise ValueError("Historical archive expanded byte bound differs")
        raw = _read_regular(self.path, MAX_ARCHIVE_BYTES)
        if {"name": self.path.name, **pin(raw)} != descriptor["archive"]:
            raise ValueError("Historical archive raw bytes differ")
        result = {}
        with zipfile.ZipFile(io.BytesIO(raw)) as archive:
            members = archive.infolist()
            if len(members) != len(expected) or {item.filename for item in members} != set(expected):
                raise ValueError("Historical archive has missing, duplicate or unexpected members")
            for item in members:
                name = item.filename
                relative = PurePosixPath(name)
                if (
                    relative.is_absolute()
                    or relative.as_posix() != name
                    or "\\" in name
                    or any(part in (".", "..") for part in relative.parts)
                    or item.is_dir()
                    or not stat.S_ISREG(item.external_attr >> 16)
                    or item.flag_bits & 1
                ):
                    raise ValueError("Historical archive member must be a safe plain file")
                expected_pin = expected[name]
                if set(expected_pin) != {"bytes", "sha256"} or item.file_size != expected_pin["bytes"]:
                    raise ValueError("Historical archive member length differs")
                with archive.open(item) as stream:
                    contents = stream.read(expected_pin["bytes"] + 1)
                if pin(contents) != expected_pin:
                    raise ValueError("Historical archive member bytes differ")
                result[name] = contents
        return result

    def extract(self, destination):
        if (
            not destination.is_absolute()
            or destination.resolve() != destination
            or destination.exists()
            or destination.is_relative_to(_ROOT.parent)
        ):
            raise ValueError("Fresh canonical external extraction directory required")
        files = self.verified_files()
        destination.mkdir(mode=0o700)
        for name, raw in files.items():
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(raw)
            path.chmod(0o444)
        return destination


_ROOT = Path(__file__).resolve().parent
HISTORICAL_PUBLIC42 = SourceArchive(
    _ROOT.parent / "historical-public42.zip",
    _ROOT.parent / "historical-public42.inventory.json",
    7279,
    "6a760119167aa29b66a8084aca8c485c67b0ab434f4e3f3c57bf7b7b371735fc",
)
NATIVE_REFERENCE = SourceArchive(
    _ROOT / "reference.zip",
    _ROOT / "reference.inventory.json",
    1815,
    "64d0fe435aece0531f56012f6fdc85cbd5d7755be96229d98bac7e52bdc875d3",
)
