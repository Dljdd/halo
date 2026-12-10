"""Stage exact public K inputs; downloads no evaluation fixtures and launches no training."""
import argparse
import json
from pathlib import Path

from bootstrap import download
from release import ROOT, load_assets, physical, require, save, verify_source


def materialize(assets, inputs):
    require(not inputs.exists() and inputs.parent.is_dir(), "Fresh external input directory required")
    requirements = json.loads((ROOT / "recipes/k96/input-requirements.json").read_bytes())
    # Public metadata cannot redefine the exact E500 initialization dependency.
    if "files" in assets["parent_e500"]:
        require(assets["parent_e500"]["files"] == requirements["adapter_files"], "Released E500 descriptor differs")
    paths = {"base_cache": inputs / "base-cache", "e500_adapter": inputs / "e500-adapter",
             "corpus": inputs / "k-corpus", "merge_output": inputs / "merged"}
    inputs.mkdir()
    base = paths["base_cache"] / ("models--" + requirements["model"].replace("/", "--")) / "snapshots" / requirements["revision"]
    receipts = {}
    for label, directory, files, model in (("base", base, requirements["base_files"], True),
                                          ("parent_e500", paths["e500_adapter"], requirements["adapter_files"], True),
                                          ("k_corpus", paths["corpus"], requirements["corpus_files"], False)):
        directory.mkdir(parents=True)
        ref = assets[label]
        receipts[label] = {}
        for name, expected in files.items():
            require(Path(name).name == name, "Flat pinned K input names required")
            remote_name = "data/" + name if label == "k_corpus" else name
            receipts[label][name] = download(ref["repo_id"], ref["revision"], remote_name, directory / name,
                                               expected["sha256"], expected["bytes"], expected_bytes=expected["bytes"],
                                               model=model, seconds=7200)
    save(inputs / "k-paths.json", {name: str(path) for name, path in paths.items()})
    save(inputs / "materialization.json", {"schema": 1, "status": "EXACT_PUBLIC_LOCAL_INPUTS_MATERIALIZED_NOT_NATIVE_PROOF",
                                           "files": receipts, "training_executed": False, "evaluation_payloads_read": False})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--assets-sha256", required=True)
    parser.add_argument("--inputs", required=True)
    args = parser.parse_args()
    verify_source()
    assets = load_assets(args.assets, args.assets_sha256, "train")
    materialize(assets, physical(args.inputs))


if __name__ == "__main__":
    main()
