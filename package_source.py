"""Build a deterministic source-only HF bundle outside the checkout; never upload."""
import argparse
import json
import sys
import zipfile

from release import ROOT, physical, pin, require, verify_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    verify_source()
    output = physical(args.output)
    require(not output.exists() and output.parent.is_dir(), "Fresh external bundle output required")
    inventory = json.loads((ROOT / "source-allowlist.json").read_bytes())
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted([*inventory["files"], "source-allowlist.json"]):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, (ROOT / name).read_bytes())
    sys.stdout.write(json.dumps({"status": "SOURCE_BUNDLE_PACKAGED_NOT_PUBLISHED", **pin(output.read_bytes())}, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
