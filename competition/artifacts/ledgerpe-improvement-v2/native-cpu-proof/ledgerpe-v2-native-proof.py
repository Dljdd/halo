"""Plan or execute one bounded CPU-only native training-data proof in the pinned Halo image."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

IMAGE = 'public.ecr.aws/whitecircle/halo@sha256:aaeab65bf047504335f83964f88e41575e0d7d4b7e3562392b68f297701425c5'
WORKSPACE = 'dylanmoraes1502'
RESOURCES = dict(cpu=(4.0, 4.0), memory=(16384, 16384), gpu=None, timeout=600,
                 startup_timeout=300, retries=0, max_containers=1, min_containers=0,
                 buffer_containers=0, scaledown_window=2, single_use_containers=True,
                 include_source=False, serialized=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worker_factory():
    def native_proof(plan):
        import hashlib
        import json
        import os
        import re
        import subprocess
        import time
        from datetime import datetime, timezone
        from pathlib import Path

        started = time.monotonic()
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(plan['billing_verified_at_utc'])).total_seconds()
        assert 0 <= age <= 900
        observed = {str(p.relative_to('/proof')): hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in Path('/proof').rglob('*') if p.is_file()}
        assert observed == plan['input_inventory']
        environment = {k: v for k, v in os.environ.items()
                       if not re.search('TOKEN|SECRET|PASSWORD|API_KEY|CREDIT_CODE', k, re.I)}
        environment.update(PYTHONPATH='/proof/bundle:/workspace', CUDA_VISIBLE_DEVICES='',
                           HF_HUB_DISABLE_IMPLICIT_TOKEN='1', HF_HUB_DISABLE_TELEMETRY='1',
                           PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='2')
        try:
            completed = subprocess.run(['python', '/proof/check.py'], cwd='/workspace', env=environment,
                                       capture_output=True, text=True, timeout=540, check=False)
            returncode, stdout, stderr = completed.returncode, completed.stdout, completed.stderr
        except subprocess.TimeoutExpired as exc:
            returncode = None
            stdout = exc.stdout.decode(errors='replace') if isinstance(exc.stdout, bytes) else exc.stdout or ''
            stderr = exc.stderr.decode(errors='replace') if isinstance(exc.stderr, bytes) else exc.stderr or ''
        result = Path('/tmp/ledgerpe-native-result.json')
        proof = json.loads(result.read_text()) if result.is_file() else None
        failed = Path('/tmp/ledgerpe-native-cache/alignment-proof-failure.json')
        diagnostics = None
        if failed.is_file() and not failed.is_symlink() and failed.stat().st_size <= 32768:
            diagnostics = json.loads(failed.read_text())
            assert isinstance(diagnostics, dict) and diagnostics.get('passed') is False
        return {'status': 'passed' if returncode == 0 and proof and proof['passed'] else 'failed',
                'returncode': returncode, 'proof': proof, 'elapsed_seconds': time.monotonic()-started,
                'stdout_tail': stdout[-4000:], 'stderr_tail': stderr[-8000:],
                'native_failure_diagnostics': diagnostics, 'timed_out': returncode is None,
                'weights_loaded': False, 'GPU_jobs': 0}
    return native_proof


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', type=Path, required=True)
    p.add_argument('--check', type=Path, required=True)
    p.add_argument('--billing-evidence', type=Path, required=True)
    p.add_argument('--plan-output', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--expected-plan-sha256')
    p.add_argument('--submit', action='store_true')
    a = p.parse_args()
    from competition.ledgerpay.modal_smoke import billing_evidence
    from competition.ledgerpay.run_smoke import build_plan, bundle_inventory
    from modal._serialization import deserialize, serialize

    billing = billing_evidence(a.billing_evidence, WORKSPACE)
    age = datetime.now(UTC) - datetime.fromisoformat(billing['verified_at_utc'])
    assert timedelta(0) <= age <= timedelta(minutes=15)
    provenance = json.loads((a.billing_evidence.parent / billing['provenance_file']).read_text())
    assert provenance['pending_usage_reserve_usd'] >= 60
    build_plan(a.bundle, Path('/tmp'), 'ledgerpe-contrastive-500-v2', Path('/workspace'),
               steps=500, method='sft-aligned')
    inventory = bundle_inventory(a.bundle, method='sft-aligned')
    assert a.check.is_file() and not a.check.is_symlink()
    inputs = {'bundle/' + name: value['sha256'] for name, value in inventory['files'].items()}
    inputs['check.py'] = sha(a.check)
    worker = worker_factory()
    raw = serialize(worker)
    assert callable(deserialize(raw, None))
    plan = {'schema': 1, 'purpose': 'native_all_row_CPU_proof_before_GPU_training', 'workspace': WORKSPACE,
            'image': IMAGE, 'builder_version': '2025.06', 'resources': RESOURCES,
            'worker_sha256': hashlib.sha256(raw).hexdigest(), 'controller_sha256': sha(Path(__file__)),
            'input_inventory': inputs, 'bundle_sha256': inventory['sha256'],
            'billing_verified_at_utc': billing['verified_at_utc'],
            'billing_evidence_sha256': sha(a.billing_evidence), 'GPU_jobs': 0, 'weights_loaded': False}
    digest = hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    a.plan_output.write_text(json.dumps({'plan_sha256': digest, 'plan': plan}, indent=2, sort_keys=True)+'\n')
    if not a.submit:
        print(json.dumps({'status': 'dry_run_only', 'plan_sha256': digest, 'provider_mutations': False}))
        return
    assert a.expected_plan_sha256 == digest and not a.output.exists()
    import modal
    workspace = modal.Workspace.from_context()
    workspace.hydrate()
    assert workspace.name == WORKSPACE
    record = {'status': 'starting', 'plan_sha256': digest, 'started_at_utc': datetime.now(UTC).isoformat()}
    a.output.write_text(json.dumps(record, indent=2)+'\n')
    with tempfile.TemporaryDirectory(prefix='ledgerpe-native-stage-') as temp:
        stage = Path(temp)
        for relative in inventory['files']:
            destination = stage/'bundle'/relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(a.bundle/relative, destination)
        shutil.copyfile(a.check, stage/'check.py')
        assert {str(x.relative_to(stage)):sha(x) for x in stage.rglob('*') if x.is_file()} == inputs
        for x in stage.rglob('*'):
            x.chmod(0o555 if x.is_dir() else 0o444)
        stage.chmod(0o555)
        image = modal.Image.from_registry(IMAGE, platform='linux/amd64').entrypoint([]).add_local_dir(stage, '/proof', copy=False)
        app = modal.App('ledgerpe-contrastive-v2-native-proof')
        function = app.function(image=image, secrets=[], **RESOURCES)(worker)
        assert billing_evidence(a.billing_evidence, WORKSPACE) == billing and sha(a.billing_evidence) == plan['billing_evidence_sha256']
        try:
            with app.run():
                record.update(status='running', modal_app_id=app.app_id)
                a.output.write_text(json.dumps(record,indent=2)+'\n')
                print(json.dumps({'status':'running','app_id':app.app_id,'GPU_jobs':0}),flush=True)
                record.update(function.remote(plan))
        except Exception as exc:
            record.update(status='failed', error_type=type(exc).__name__)
        finally:
            record['finished_at_utc'] = datetime.now(UTC).isoformat()
            raw_record = (json.dumps(record, indent=2, sort_keys=True)+'\n').encode()
            for name in ('HF_TOKEN','GH_TOKEN','MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','MODAL_CREDIT_CODE','OPENROUTER_API_KEY','WHITECIRCLE_API_KEY'):
                assert not os.environ.get(name) or os.environ[name].encode() not in raw_record
            a.output.write_bytes(raw_record)
    print(json.dumps({'status':record['status'],'output':str(a.output)}))
    if record['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
