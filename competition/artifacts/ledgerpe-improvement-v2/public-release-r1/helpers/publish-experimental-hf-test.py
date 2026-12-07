import hashlib,importlib.util,importlib.metadata,json,os,subprocess,sys,tempfile,unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
spec=importlib.util.spec_from_file_location('publisher','/helper.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)
ENV={name:'synthetic-only-'+name+'-0123456789' for name in p.SECRET_NAMES};SECRETS=tuple(v.encode() for v in ENV.values());REPO='dylowisp/ledgerpe-halo-contrastive-incidents';HEAD='1'*40

def file_entry(raw):return {'bytes':len(raw),'sha256':p.sha(raw),'git_blob_sha1':hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()}
def receipt(repo=REPO):
 files={'README.md':file_entry(b'LedgerPe experimental synthetic publication fixture')}
 return {'schema':1,'status':'verified_private_experimental_backup','repo_id':repo,'repo_type':p.REPOSITORIES[repo],'private':True,'revision':HEAD,'plan_sha256':'2'*64,'inventory_sha256':p.sha(p.canonical(files)),'files':files,'journal':'/original/private-upload-journal','existing_repositories_modified':False,'public_release_performed':False,'artifact_role':'experimental_not_selected','selection_effect':'none','checked_at_utc':'2026-12-07T00:00:00Z'}
def reconciliation(r):
 old='*.pt filter=lfs diff=lfs merge=lfs -text\n';new=old+'tokenizer.json filter=lfs diff=lfs merge=lfs -text\n'
 report={'repo_id':r['repo_id'],'revision':HEAD,'main':HEAD,'private':True,'file_count':len(r['files'])+1,'extra_files':['.gitattributes'],'missing_files':[],'file_mismatches':[],'gitattributes':{key:{'text':value,'bytes':len(value.encode()),'sha256':p.sha(value.encode())} for key,value in [('initial',old),('uploaded',new)]},'provider_mutations':False,'model_calls':0}
 managed={'.gitattributes':file_entry(new.encode())};r.update(original_verifier_passed=False,verification_method='read_only_reconciliation',reconciliation_report_sha256=p.sha(p.canonical(report)),original_stopped_journal='/original/stopped-journal',server_managed_files=managed,reconciliation_reason='single server-managed tokenizer LFS rule')
 return report,managed

class Api:
 endpoint='https://huggingface.co'
 def __init__(self,r,journal,managed=None,fail=None):self.r=r;self.journal=journal;self.managed=managed or {};self.fail=fail;self.calls=[];self.private=True
 def whoami(self):self.calls.append('whoami');return {'name':'dylowisp'}
 def repo_info(self,repo_id,**kwargs):
  self.calls.append('info');assert repo_id==self.r['repo_id'];assert kwargs=={'repo_type':self.r['repo_type'],'revision':'main','files_metadata':True,'timeout':30}
  entries={**self.r['files'],**self.managed};rows=[SimpleNamespace(rfilename=n,size=e['bytes'],blob_id=e['git_blob_sha1'],lfs=None) for n,e in entries.items()]
  if self.fail=='inventory' and not self.private:rows.append(SimpleNamespace(rfilename='unexpected.txt',size=1,blob_id='9'*40,lfs=None))
  return SimpleNamespace(id=repo_id,sha=('9'*40 if self.fail=='head' else HEAD),private=self.private,gated=False,siblings=rows)
 def update_repo_settings(self,**kwargs):
  self.calls.append('visibility');assert kwargs=={'repo_id':self.r['repo_id'],'repo_type':self.r['repo_type'],'visibility':'public'}
  root=self.journal/self.r['repo_id'].split('/')[1];assert list(root.glob('*visibility-intent.json'))
  self.private=False
  if self.fail=='timeout':raise TimeoutError('synthetic visibility effect unknown')

class Tests(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name);self.journal=self.root/'publication-journal'
 def test_only_three_new_targets_and_exact_verified_private_receipt(self):
  r=receipt();self.assertEqual(p.validate_inputs(r,REPO,HEAD),{})
  for repo in ('dylowisp/ledgerpe-gemma4-halo-mixed-500','dylowisp/ledgerpe-halo-writeup'):
   with self.subTest(repo=repo),self.assertRaises(ValueError):p.validate_inputs(r,repo,HEAD)
  for key,value in [('status','pending'),('private',False),('revision','3'*40),('selection_effect','selected'),('artifact_role','selected_model')]:
   changed=deepcopy(r);changed[key]=value
   with self.subTest(key=key),self.assertRaises(ValueError):p.validate_inputs(changed,REPO,HEAD)
 def test_visibility_only_preserves_full_inventory_and_durable_intent(self):
  r=receipt();api=Api(r,self.journal);result=p.publish(r,'3'*64,HEAD,self.journal,SECRETS,api,{})
  self.assertFalse(result['private_after']);self.assertFalse(result['content_changed']);self.assertFalse(result['anonymous_access_verified']);self.assertEqual(result['selection_effect'],'none');self.assertEqual(api.calls,['whoami','info','visibility','info'])
  self.assertTrue(list((self.journal/REPO.split('/')[1]).glob('*verification-complete.json')))
 def test_ambiguous_visibility_effect_locks_out_blind_retry(self):
  r=receipt();api=Api(r,self.journal,fail='timeout')
  with self.assertRaises(TimeoutError):p.publish(r,'3'*64,HEAD,self.journal,SECRETS,api,{})
  original=list(api.calls)
  with self.assertRaises(FileExistsError):p.publish(r,'3'*64,HEAD,self.journal,SECRETS,api,{})
  self.assertEqual(original,api.calls);records=[json.loads(x.read_text()) for x in (self.journal/REPO.split('/')[1]).glob('*attempt-stopped.json')];self.assertTrue(records[0]['remote_effect_unknown']);self.assertFalse(records[0]['automatic_retry_allowed'])
 def test_wrong_head_before_and_inventory_change_after_never_mark_complete(self):
  for failure in ('head','inventory'):
   with self.subTest(failure=failure),tempfile.TemporaryDirectory() as tmp:
    r=receipt();journal=Path(tmp)/'journal';api=Api(r,journal,fail=failure)
    with self.assertRaises(ValueError):p.publish(r,'3'*64,HEAD,journal,SECRETS,api,{})
    self.assertFalse(list((journal/REPO.split('/')[1]).glob('*verification-complete.json')))
    self.assertEqual('visibility' in api.calls,failure=='inventory')
 def test_reconciled_receipt_preserves_false_original_verifier_and_exact_managed_attrs(self):
  r=receipt('dylowisp/ledgerpe-gemma4-halo-contrastive-500');report,managed=reconciliation(r);self.assertEqual(p.validate_inputs(r,r['repo_id'],HEAD,report),managed)
  api=Api(r,self.journal,managed);result=p.publish(r,'3'*64,HEAD,self.journal,SECRETS,api,managed);self.assertFalse(result['original_verifier_passed']);self.assertIn('.gitattributes',result['files'])
  for field in ('missing_files','file_mismatches','extra_files'):
   changed=deepcopy(report);changed[field]=['unexpected']
   with self.subTest(field=field),self.assertRaises(ValueError):p.validate_inputs(r,r['repo_id'],HEAD,changed)
  changed=deepcopy(report);changed['gitattributes']['uploaded']['text']+='*.evil filter=lfs\n'
  with self.assertRaises(ValueError):p.validate_inputs(r,r['repo_id'],HEAD,changed)
 def test_receipt_bytes_all7_values_and_duplicate_keys_are_guarded(self):
  path=self.root/'receipt.json';r=receipt();raw=json.dumps(r).encode();path.write_bytes(raw);self.assertEqual(p.read_json(path,p.sha(raw),SECRETS),r)
  with self.assertRaises(ValueError):p.read_json(path,'0'*64,SECRETS)
  for value in SECRETS:
   raw=json.dumps({'secret':value.decode()},ensure_ascii=True).encode();path.write_bytes(raw)
   with self.assertRaises(ValueError):p.read_json(path,p.sha(raw),SECRETS)
  raw=b'{"same":1,"same":2}';path.write_bytes(raw)
  with self.assertRaises(ValueError):p.read_json(path,p.sha(raw),SECRETS)
 def test_local_default_requires_no_hf_sdk_and_performs_no_provider_call(self):
  raw=json.dumps(receipt()).encode();path=self.root/'receipt.json';path.write_bytes(raw)
  command=[sys.executable,'/helper.py','--receipt',str(path),'--receipt-sha256',p.sha(raw),'--repo-id',REPO,'--expected-head',HEAD,'--expected-helper-sha256',p.sha(Path('/helper.py').read_bytes()),'--journal-root',str(self.journal)]
  output=subprocess.check_output(command,env={**os.environ,**ENV},text=True);result=json.loads(output);self.assertFalse(result['provider_mutations']);self.assertFalse(self.journal.exists())

if __name__=='__main__':unittest.main()
