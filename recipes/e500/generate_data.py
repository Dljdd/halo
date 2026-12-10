"""Generate or verify exact original E500 bytes and reconstruct selected rows."""

import argparse
import hashlib
import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / 'source'))

curriculum = importlib.import_module("competition.ledgerpe_curriculum.curriculum")
frontend = importlib.import_module("competition.ledgerpe_curriculum.frontend")


def digest(raw):
    return {'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def save_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n')


def verify_sources():
    inventory = json.loads((ROOT / 'source-inventory.json').read_text())
    for name, expected in inventory['files'].items():
        path = ROOT / 'source' / name
        if path.is_symlink() or digest(path.read_bytes()) != {k: expected[k] for k in ('bytes', 'sha256')}:
            raise ValueError('Frozen source differs: ' + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='Fresh local output; never overwritten')
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--source', type=Path, help='Existing exact original source8a676…')
    choice.add_argument('--regenerate-original', action='store_true', help='Original fixed620001 generator and exact compact serializer; no candidate search')
    args = parser.parse_args()
    verify_sources()
    lineage = json.loads((ROOT / 'lineage/e500-parent-lineage.json').read_text())
    output = args.output.absolute()
    if output.exists() or output.is_symlink() or output.resolve() != output or not output.parent.is_dir():
        raise ValueError('Fresh canonical output with existing parent required')
    output.mkdir()
    report = {'schema': 1, 'status': 'STARTED_SINGLE_RECONSTRUCTION', 'model_provider_calls': 0, 'evaluation_payloads_read': False, 'training_executed': False, 'root_seed': 620001, 'split_seed': 42}
    save_json(output / 'reconstruction-report.json', report)
    try:
        if args.source:
            source = args.source.absolute()
            if source.is_symlink() or source.resolve() != source or not source.is_file():
                raise ValueError('Canonical regular original source required')
            raw = source.read_bytes()
        else:
            plan_raw = (ROOT / 'lineage/original-generation-plan.json').read_bytes()
            if hashlib.sha256(plan_raw).hexdigest() != 'aff4c1c837091a1cd279082846b36bfdc19f8b027380acbec5bb7837e6d9b5c3':
                raise ValueError('Exact original generation plan differs')
            plan = json.loads(plan_raw)
            if (plan['root_seed'], plan['coverage_batches'], plan['background_batches'], plan['one_shot']) != (620001, 16, 3, True):
                raise ValueError('Exact original generation parameters differ')
            lessons, receipt = curriculum.build_mixture(620001)
            # Original train-freeze driver uses canonical compact JSON, never default whitespace.
            raw = b''.join(canonical(curriculum.build_example(lesson)) + b'\n' for lesson in lessons)
            save_json(output / 'reconstructed-mixture-receipt.json', receipt)
            report['generation_plan_sha256'] = hashlib.sha256(plan_raw).hexdigest()
            report['original_compact_serializer_used'] = True
        report['original_source'] = digest(raw)
        if report['original_source'] != lineage['training_input_files']['original-source-trajectories.jsonl']:
            raise ValueError('Original corpus differs: stop; no filtering, repair, redraw or retry')
        (output / 'original-source-trajectories.jsonl').write_bytes(raw)
        manifest, splits, audit, selected = frontend.prepare_training(raw, lineage['protocol_training']['original_source_sha256'])
        report['selected_source'] = digest(selected)
        if report['selected_source'] != lineage['training_input_files']['source-trajectories.jsonl']:
            raise ValueError('Selected corpus differs: stop; no filtering, repair, redraw or retry')
        for split, expected in lineage['alignment_summary']['splits'].items():
            actual = manifest['splits'][split]
            if any(actual[key] != expected[key] for key in ('case_count', 'variant_count', 'row_count')):
                raise ValueError('Original split geometry differs')
        manifest_raw = (json.dumps(manifest, indent=2, sort_keys=True) + '\n').encode()
        audit_raw = (json.dumps(audit, indent=2, sort_keys=True) + '\n').encode()
        for name, content in [('assisted-manifest.json', manifest_raw), ('rationale-audit.json', audit_raw)]:
            report[name] = digest(content)
            if digest(content) != lineage['training_input_files'][name]:
                raise ValueError('Original metadata differs: ' + name)
        (output / 'source-trajectories.jsonl').write_bytes(selected)
        (output / 'assisted-manifest.json').write_bytes(manifest_raw)
        (output / 'rationale-audit.json').write_bytes(audit_raw)
        for split, rows in splits.items():
            (output / (split + '.jsonl')).write_bytes(b''.join(canonical(row) + b'\n' for row in rows))
        report.update(status='EXACT_ORIGINAL_AND_SELECTED_CORPORA_AND_SPLITS_RECONSTRUCTED', splits={name:{key:manifest['splits'][name][key] for key in ('case_count','variant_count','row_count','purpose')} for name in splits}, native_token_mask_proof_executed=False, original_Arrow_bytes_reconstructed=False)
    except Exception as exc:
        report.update(status='STOPPED_NO_RETRY', error=str(exc))
        save_json(output / 'reconstruction-report.json', report)
        raise
    save_json(output / 'reconstruction-report.json', report)
    sys.stdout.write(json.dumps(report, sort_keys=True) + "\n")


if __name__ == '__main__':
    main()
