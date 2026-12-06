"""Verify this archive and replay TRAIN36 from its frozen runtime without model calls."""

import argparse
import gzip
import hashlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

CHILD = r"""
import hashlib
import json
import sys
from collections import deque
from pathlib import Path
from competition.ledgerpay.hosted import evaluate_model
from competition.ledgerpay.policy import ChatPolicy
from competition.ledgerpay.serve_evaluate import verify_aligned_candidate, verify_server_identity
from competition.ledgerpay.training_diagnostic import development_scenarios, verify_frozen_development, check_development_pair

archive, inputs = map(Path,sys.argv[1:])
load=lambda p:json.loads(p.read_text())
provenance=load(archive/'modal-provenance.json')
plan=provenance['plan']
summary=load(archive/'summary.json')
assert verify_frozen_development(inputs/'development_manifest.json')==summary['frozen_evaluation']
verify_aligned_candidate(summary['merged_model']['export_provenance'])
assert summary['merged_model']['copied_files']==plan['merged_inventory']['files']
class ReplayPolicy(ChatPolicy):
    def __init__(self, report):
        super().__init__('http://127.0.0.1:19001/v1',report['model'],seed=report['seed'],request_limit=108,max_output_tokens=768)
        self.pending=deque(report['request_traces'])
    def complete(self,messages):
        trace=self.pending.popleft()
        assert messages==trace['messages']
        assert trace['case_id']==self._case_id
        assert trace['error_type'] is None
        assert trace['returned_model']==self.model
        assert trace['request_parameters']==self.parameters
        self._request_traces.append(trace)
        return trace['response']
scenarios=development_scenarios()
reports={}
results={}
for phase in ('base','trained'):
    original=load(archive/f'{phase}-seed61001.json')
    policy=ReplayPolicy(original)
    replayed=json.loads(json.dumps(evaluate_model(scenarios,policy)))
    assert not policy.pending
    for key in ('aggregate','by_family','cases','evaluation_contract','investigations','completed_evaluation','request_traces','usage'):
        assert original[key]==replayed[key],(phase,key)
    identity=load(archive/f'serving-identity-{phase}.json')
    verify_server_identity(identity['models'],identity['server_version'],identity['server_info'],identity['alias'],identity['model_root'])
    assert identity['ready'] and identity['stopped'] and identity['returncode']==0
    assert identity['image_id']==plan['image']
    reports[phase]=original
    results[phase]={
        'success_count':sum(c['task_success'] for c in original['cases']),
        'completed_count':sum(c['completed'] for c in original['cases']),
        'required_settlements_correct':sum(c['settlements_correct'] for c in original['cases'] if c['settlement_required']),
        'required_settlement_count':sum(c['settlement_required'] for c in original['cases']),
        'request_count':len(original['request_traces']),
    }
assert check_development_pair(reports['base'],reports['trained'],'ledgerpay-trained')==summary['comparison']
print(json.dumps({'status':'passed','results':results,'purpose':'training_family_development_only','not_valid_final_score':True,'network_calls':0,'model_calls':0,'jobs':0}))
"""


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def verify(archive: Path) -> dict:
    inventory = json.loads((archive / "inventory.json").read_text())
    actual = {str(p.relative_to(archive)) for p in archive.rglob("*") if p.is_file()}
    assert actual == set(inventory["files"]) | {"inventory.json"}
    for name, entry in inventory["files"].items():
        path = archive / name
        assert not path.is_symlink()
        raw = path.read_bytes()
        assert len(raw) == entry["bytes"] and digest(raw) == entry["sha256"], name
        if name.endswith(".gz"):
            assert digest(gzip.decompress(raw)) == entry["decompressed_sha256"], name
    provenance = json.loads((archive / "modal-provenance.json").read_text())
    for name, entry in provenance["files"].items():
        raw = (
            gzip.decompress((archive / (name + ".gz")).read_bytes())
            if name.endswith(".log")
            else (archive / name).read_bytes()
        )
        assert len(raw) == entry["bytes"] and digest(raw) == entry["sha256"], name
    plan = provenance["plan"]
    assert plan == json.loads((archive / "reviewed-plan.json").read_text())["plan"]
    assert plan["sha256"] == digest(
        json.dumps({k: v for k, v in plan.items() if k != "sha256"}, sort_keys=True, separators=(",", ":")).encode()
    )
    with tempfile.TemporaryDirectory() as temporary:
        inputs = Path(temporary)
        with tarfile.open(archive / "frozen-inputs.tar.gz", "r:gz") as bundle:
            members = bundle.getmembers()
            assert len(members) == 18 and {m.name for m in members} == set(plan["bundle_inventory"]["files"])
            for member in members:
                relative = Path(member.name)
                assert member.isfile() and not relative.is_absolute() and ".." not in relative.parts
                raw = bundle.extractfile(member).read()
                entry = plan["bundle_inventory"]["files"][member.name]
                assert len(raw) == entry["bytes"] and digest(raw) == entry["sha256"]
                target = inputs / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(raw)
        env = {**os.environ, "PYTHONPATH": str(inputs), "PYTHONDONTWRITEBYTECODE": "1"}
        result = subprocess.run(
            [sys.executable, "-c", CHILD, str(archive), str(inputs)],
            cwd=inputs,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    return json.loads(result.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.archive.resolve())
    raw = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(raw)
    sys.stdout.write(raw)


if __name__ == "__main__":
    main()
