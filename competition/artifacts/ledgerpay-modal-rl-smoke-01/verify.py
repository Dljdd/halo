"""Verify downloaded RL smoke evidence without unpickling checkpoints or loading weights."""
import ast
import gzip
import hashlib
import json
import math
import pickletools
import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

from competition.ledgerpay.training_preflight import check_checkpoint

source = Path('/artifact')
target = Path('/workspace/competition/artifacts/ledgerpay-modal-rl-smoke-01')
target.mkdir(exist_ok=False)
metadata = json.loads((source/'metadata.json').read_text())
state = json.loads((source/'checkpoint-2/trainer_state.json').read_text())
recipe = json.loads((source/'smoke.yaml').read_text())
structure = check_checkpoint(source/'checkpoint-2', True)
assert structure['global_step'] == 2 and structure['tensor_count'] == 230
assert metadata['status'] == 'complete' and metadata['training_verified'] is True and metadata['method'] == 'offline-grpo'
assert recipe['generate_eval_examples'] is False and recipe['bf16'] is True and 'use_cpu' not in recipe
assert recipe['max_steps'] == 2 and recipe['lora_r'] == 16 and recipe['warmup_steps'] == 2
history = state['log_history']
training = [{key:row[key] for key in ('step','loss','grad_norm','learning_rate','epoch')} for row in history if 'loss' in row]
assert [row['step'] for row in training] == [1,2]
assert all(math.isfinite(row['loss']) and math.isfinite(row['grad_norm']) and row['grad_norm'] > 0 for row in training)
assert all(math.isfinite(row[key]) for row in history for key in ('loss','eval_loss','grad_norm') if key in row)
logs = {}
for name in ('train.log','resume.log'):
 data = (source/name).read_bytes()
 records = []
 for match in re.finditer(r"\{'(?:loss|eval_loss|train_runtime)'[^\r\n]*\}",data.decode()):
  record=ast.literal_eval(match.group())
  if 'loss' in record or 'grad_norm' in record:
   assert math.isfinite(float(record['loss'])) and math.isfinite(float(record['grad_norm'])) and float(record['grad_norm']) > 0
  records.append(record)
 assert records
 logs[name]={'rounded_stdout_metrics':records,'raw_bytes':len(data),'raw_sha256':hashlib.sha256(data).hexdigest()}
 (target/(name+'.gz')).write_bytes(gzip.compress(data,mtime=0))
resume_text=(source/'resume.log').read_text()
assert 'Resuming training from checkpoint with epoch 0 and global step 1' in resume_text
assert '0 expert + 230 attention tensors' in resume_text
assert '4 batches to resume from the exact training state' in resume_text
assert 'Saved PEFT adapters to /tmp/ledgerpay-smoke/ledgerpay-gemma-rl-smoke-01/checkpoints/checkpoint-2' in resume_text
assert 'Training completed.' in resume_text
saved_state={}
required_keys={'optimizer.pt':{'state','param_groups','exp_avg','exp_avg_sq'},'scheduler.pt':{'last_epoch','_last_lr'},'rng_state.pth':{'python','numpy','cpu','cuda'}}
for name,required in required_keys.items():
 with zipfile.ZipFile(source/'checkpoint-2'/name) as archive:
  assert archive.testzip() is None
  payload=next(entry for entry in archive.namelist() if entry.endswith('data.pkl'))
  strings={arg for op,arg,_ in pickletools.genops(archive.read(payload)) if op.name in ('SHORT_BINUNICODE','BINUNICODE','UNICODE')}
  assert required <= strings
  saved_state[name]={'zip_integrity_passed':True,'expected_state_keys_present':sorted(required),'tensor_storage_records':sum('/data/' in entry for entry in archive.namelist()),'pickle_executed':False}
for name in ('metadata.json','smoke.yaml','modal-plan.json'):
 shutil.copyfile(source/name,target/name)
for name in ('adapter_config.json','trainer_state.json'):
 shutil.copyfile(source/'checkpoint-2'/name,target/name)
files={str(path.relative_to(source)):{'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest()} for path in sorted(source.rglob('*')) if path.is_file()}
summary={'purpose':'separate_fresh_base_offline_GRPO_two_step_resume_smoke_not_primary_SFT_or_quality_gain','model':recipe['model_name_or_path'],'revision':recipe['model_revision'],'hardware':metadata['preflight']['cuda']['observed'],'halo_version':'1.3.0','method':'offline-grpo','global_step':2,'lora_rank':16,'tensor_count':230,'started_at_utc':metadata['started_at'],'finished_at_utc':metadata['finished_at'],'runner_wall_seconds':(datetime.fromisoformat(metadata['finished_at'])-datetime.fromisoformat(metadata['started_at'])).total_seconds(),'exact_checkpoint_history':history,'checkpoint_training_metrics':training,'stdout_logs':logs,'checkpoint_structure':structure,'saved_state_archive_checks':saved_state,'resume':{'from_step':1,'completed_step':2,'adapters_restored':230,'dataloader_batches_skipped':4,'fresh_final_checkpoint_required_by_runner':True,'bitwise_resume_equivalence_checked':False},'finite_training_and_validation_losses':True,'positive_finite_training_grad_norms':True,'settings':recipe,'full_checkpoint_files':files,'weights_loaded_for_local_verification':False,'served_or_merged_verified':False,'heldout_benchmark_evaluated':False,'model_quality_improvement_verified':False,'primary_candidate':False,'final_cost_usd':None}
(target/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
shutil.copyfile('/proof/ledgerpay-verify-rl-smoke.py',target/'verify.py')
print(json.dumps({'verified':True,'global_step':2,'tensor_count':230,'lora_rank':16,'runner_wall_seconds':summary['runner_wall_seconds'],'metrics':training,'artifact_directory':str(target)},indent=2))
