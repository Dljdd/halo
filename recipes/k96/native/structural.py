import hashlib
import json
import math
import re
import struct
from pathlib import Path


def build_merged_reader():
    """Check complete shard coverage against the pinned base index without loading tensor values."""

    def inspect(root: Path, base_index: Path) -> dict:
        if root.is_symlink() or root.resolve() != root or not root.is_dir():
            raise ValueError("Merged model must be a regular local directory")
        config = json.loads((root / "config.json").read_text())
        if config.get("model_type") != "gemma4" or config.get("architectures") != ["Gemma4ForConditionalGeneration"]:
            raise ValueError("Merged model config is not the pinned Gemma architecture")
        index = json.loads((root / "model.safetensors.index.json").read_text())
        weights = index["weight_map"]
        if not weights or set(weights) != set(json.loads(base_index.read_text())["weight_map"]):
            raise ValueError("Merged tensor names differ from the pinned base")
        shards = set(weights.values())
        if any(not re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors", name) for name in shards):
            raise ValueError("Unsafe merged shard path")
        if {item.name for item in root.glob("*.safetensors")} != shards:
            raise ValueError("Merged shard files differ from the index")
        files, seen, total = {}, set(), 0
        for item in sorted(root.rglob("*")):
            if item.is_symlink() or not (item.is_file() or item.is_dir()):
                raise ValueError("Merged output contains a symlink or special file")
            relative = str(item.relative_to(root))
            if (
                (relative != ".gitattributes" and any(part.startswith(".") for part in item.relative_to(root).parts))
                or (relative == ".gitattributes" and not item.is_file())
                or "cache" in item.parts
                or item.suffix in (".pt", ".pth", ".bin")
            ):
                raise ValueError("Merged output contains unsupported training state or cache")
            if item.is_dir():
                continue
            if item.name in shards:
                with item.open("rb") as stream:
                    header_size = struct.unpack("<Q", stream.read(8))[0]
                    if not 2 <= header_size <= 16 * 1024**2:
                        raise ValueError("Invalid merged safetensors header")
                    header = json.loads(stream.read(header_size))
                offset = 0
                tensors = [(name, entry) for name, entry in header.items() if name != "__metadata__"]
                for name, tensor in sorted(tensors, key=lambda pair: pair[1]["data_offsets"][0]):
                    shape, span, dtype = tensor["shape"], tensor["data_offsets"], tensor["dtype"]
                    if (
                        name in seen
                        or weights.get(name) != item.name
                        or dtype not in ("BF16", "F16", "F32")
                        or not isinstance(shape, list)
                        or not all(type(size) is int and size > 0 for size in shape)
                        or not isinstance(span, list)
                        or len(span) != 2
                        or not all(type(value) is int and value >= 0 for value in span)
                        or span != [offset, offset + math.prod(shape) * (4 if dtype == "F32" else 2)]
                    ):
                        raise ValueError("Merged tensor header or index coverage is invalid")
                    seen.add(name)
                    offset = span[1]
                if item.stat().st_size != 8 + header_size + offset:
                    raise ValueError("Merged shard is truncated")
                total += offset
            digest = hashlib.sha256()
            with item.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024**2), b""):
                    digest.update(chunk)
            files[relative] = {"bytes": item.stat().st_size, "sha256": digest.hexdigest()}
        if seen != set(weights) or index.get("metadata", {}).get("total_size") != total:
            raise ValueError("Merged tensor coverage or byte count is incomplete")
        return {"files": files, "tensor_count": len(seen), "structural_verified": True, "serving_verified": False}

    return inspect
