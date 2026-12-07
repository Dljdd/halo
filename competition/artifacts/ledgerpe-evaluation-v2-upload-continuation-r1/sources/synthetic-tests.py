import importlib.util,json,hashlib,tempfile,unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
spec=importlib.util.spec_from_file_location('continuation','/helper.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
h=m.load_scanner(Path('/upload-helper.py'));ENV={name:'synthetic-only-'+name+'-0123456789' for name in m.SECRET_NAMES};SECRETS=h.configured_secrets(ENV)

class Api:
 endpoint='https://huggingface.co'
 def __init__(self,fixture,fail=None):self.f=fixture;self.fail=fail;self.calls=[];self.uploaded=False
 def whoami(self):self.calls.append('identity');return {'name':'dylowisp'}
 def create_repo(self,*a,**k):raise AssertionError('Continuation must never call create')
 def repo_info(self,repo,**kwargs):
  self.calls.append('info');assert repo==m.REPO and kwargs=={'repo_type':'dataset','revision':'main','files_metadata':True,'timeout':120}
  attr=m.INITIAL_FILES['.gitattributes'];rows=[SimpleNamespace(rfilename='.gitattributes',size=attr['bytes'],blob_id=attr['git_blob_sha1'],lfs=None)]
  if self.uploaded:
   for name,record in self.f.plan['files'].items():rows.append(SimpleNamespace(rfilename=name,size=record['bytes'],blob_id=record['git_blob_sha1'],lfs=None))
  if self.fail=='nonempty' and not self.uploaded:rows.append(SimpleNamespace(rfilename='unexpected.txt',size=1,blob_id='f'*40,lfs=None))
  if self.fail=='attrs' and self.uploaded:rows[0].size+=1
  return SimpleNamespace(id=m.REPO,private=True,gated=False,sha='2'*40 if self.uploaded else m.HEAD,siblings=rows)
 def create_commit(self,**kwargs):
  self.calls.append('upload');assert kwargs['repo_id']==m.REPO and kwargs['repo_type']=='dataset' and kwargs['parent_commit']==m.HEAD and kwargs['revision']=='main' and kwargs['num_threads']==1 and len(kwargs['operations'])==121
  assert (self.f.journal/'006-continuation-intent.json').is_file() and (self.f.journal/'008-continuation-upload-intent.json').is_file()
  self.uploaded=True
  if self.fail=='timeout':raise TimeoutError('synthetic commit effect unknown')
  return SimpleNamespace(oid='2'*40)

class Fixture:
 def __init__(self,root):
  self.root=root;self.journal=root/'journal'/m.REPO.split('/')[1];self.journal.mkdir(parents=True)
  snapshot=root/'snapshot';folder=snapshot/'files';folder.mkdir(parents=True)
  (folder/'README.md').write_text('LedgerPe experimental competition README corrected command')
  for index in range(120):(folder/f'opaque-{index:03}.txt').write_text('explicit synthetic fixture '+str(index))
  records=h.scan_tree(folder,SECRETS)
  original_files=deepcopy(records);raw=b'LedgerPe experimental competition previous command';original_files['README.md']={'bytes':len(raw),'sha256':m.digest(raw),'git_blob_sha1':hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()}
  base={'repo_id':m.REPO,'repo_type':'dataset','private':True,'helper_source_sha256':m.HELPER_SHA,'artifact_role':'experimental_not_selected','selection_effect':'none','quality_gain_asserted':False,'public_visibility_change_authorized':False,'journal_root':str(root/'journal')}
  self.original={**base,'files':original_files};self.original['sha256']=m.digest(m.canonical(self.original));m.ORIGINAL_PLAN_SHA=self.original['sha256']
  self.plan={**base,'files':records,'snapshot':str(snapshot),'folder':str(folder),'evidence_files':{},'inventory_sha256':m.digest(m.canonical(records))};self.plan['sha256']=m.digest(m.canonical(self.plan))
  self.events=[{'sequence':i+1,'plan_sha256':m.ORIGINAL_PLAN_SHA,'phase':phase,'status':status} for i,(phase,status) in enumerate([('identity','intent'),('identity','verified'),('create','intent'),('create','failed-or-unknown'),('attempt','stopped')])]
  self.events[1]['account']='dylowisp';self.events[2].update(repo_id=m.REPO,private=True,exist_ok=False);self.events[3].update(remote_effect_unknown=True,error_type='ReadTimeout');self.events[4]['requires_manual_reconciliation']=True
  (self.journal/'plan.json').write_text(json.dumps(self.original))
  for name,event in zip(m.EVENT_NAMES,self.events,strict=True):(self.journal/name).write_text(json.dumps(event))
  self.report={'journal_exists':True,'events':self.events};self.proof={'repo_id':m.REPO,'exists':True,'private':True,'revision':m.HEAD,'files':m.INITIAL_FILES,'provider_mutations':False}
 def validate(self):return m.validate(self.original,self.plan,self.plan['sha256'],self.proof,self.report,self.journal,h,SECRETS)
 def run(self,api):return m.execute(self.original,self.plan,self.events,self.journal,h,SECRETS,api,SimpleNamespace)

class Tests(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.f=Fixture(Path(self.tmp.name))
 def test_only_reviewed_readme_diff_and_pinned_empty_original_attempt_validate(self):self.assertEqual(len(self.f.validate()),5)
 def test_non_readme_change_or_previous_upload_journal_cannot_continue(self):
  original=deepcopy(self.f.plan);self.f.plan['files']['opaque-000.txt']['sha256']='f'*64;self.f.plan['sha256']=m.digest(m.canonical({k:v for k,v in self.f.plan.items() if k!='sha256'}))
  with self.assertRaises(ValueError):self.f.validate()
  self.f.plan=original;(self.f.journal/'006-prior-upload-intent.json').write_text('{}')
  with self.assertRaises(ValueError):self.f.validate()
 def test_success_makes_one_parent_bound_commit_no_create_and_preserves_original_events(self):
  self.f.validate();before={name:(self.f.journal/name).read_bytes() for name in m.EVENT_NAMES};api=Api(self.f);receipt=self.f.run(api)
  self.assertEqual(api.calls,['identity','info','upload','info']);self.assertTrue(receipt['private']);self.assertEqual(receipt['status'],'verified_private_experimental_backup');self.assertEqual(len(receipt['files']),121)
  self.assertEqual(before,{name:(self.f.journal/name).read_bytes() for name in m.EVENT_NAMES});audit=json.loads((self.f.journal/'010-continuation-audit.json').read_text());self.assertEqual(audit['remote_files_including_attrs'],122);self.assertFalse(audit['original_create_retried']);self.assertTrue(audit['original_creation_timed_out']);self.assertTrue(audit['existing_empty_target_was_modified'])
  count=len(api.calls)
  with self.assertRaises(FileExistsError):self.f.run(api)
  self.assertEqual(count,len(api.calls))
 def test_live_repository_nonempty_blocks_all_uploads_after_intent(self):
  self.f.validate();api=Api(self.f,'nonempty')
  with self.assertRaises(ValueError):self.f.run(api)
  self.assertNotIn('upload',api.calls);self.assertTrue((self.f.journal/'006-continuation-intent.json').exists());self.assertFalse((self.f.journal/'continuation-receipt.json').exists())
 def test_ambiguous_commit_is_retained_and_never_retried(self):
  self.f.validate();api=Api(self.f,'timeout')
  with self.assertRaises(TimeoutError):self.f.run(api)
  stopped=json.loads((self.f.journal/'continuation-stopped.json').read_text());self.assertTrue(stopped['commit_effect_unknown']);self.assertFalse(stopped['automatic_retry_allowed'])
  count=len(api.calls)
  with self.assertRaises(FileExistsError):self.f.run(api)
  self.assertEqual(count,len(api.calls));self.assertFalse((self.f.journal/'continuation-receipt.json').exists())
 def test_server_attrs_change_stops_without_success_receipt(self):
  self.f.validate();api=Api(self.f,'attrs')
  with self.assertRaises(ValueError):self.f.run(api)
  self.assertFalse((self.f.journal/'continuation-receipt.json').exists())
 def test_changed_snapshot_or_bad_proof_is_rejected_offline(self):
  self.f.proof['private']=False
  with self.assertRaises(ValueError):self.f.validate()
  self.f.proof['private']=True;(Path(self.f.plan['folder'])/'opaque-000.txt').write_text('changed')
  with self.assertRaises(ValueError):self.f.validate()

if __name__=='__main__':unittest.main()
