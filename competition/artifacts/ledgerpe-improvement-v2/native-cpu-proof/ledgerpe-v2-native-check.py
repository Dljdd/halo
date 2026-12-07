"""Prove every aligned row with the native Halo loader and loss collator, without weights or CUDA."""

import json
from pathlib import Path

from competition.ledgerpay.run_smoke import build_plan
from competition.ledgerpay.training_preflight import verify_aligned_runtime

bundle = Path('/proof/bundle')
plan = build_plan(bundle, Path('/tmp'), 'ledgerpe-contrastive-500-v2', Path('/workspace'),
                  steps=500, method='sft-aligned')
proof = verify_aligned_runtime(bundle / 'aligned-dataset', plan['config'], Path('/tmp/ledgerpe-native-cache'))
assert proof['passed'] is True and proof['gpu_used'] is False and proof['weights_loaded'] is False
Path('/tmp/ledgerpe-native-result.json').write_text(json.dumps(proof, sort_keys=True) + '\n')
print(json.dumps({'passed': True, 'decision_rows': proof['decision_rows'], 'gpu_used': False}))
