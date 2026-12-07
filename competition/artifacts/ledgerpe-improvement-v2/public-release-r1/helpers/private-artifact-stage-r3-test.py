import gzip,hashlib,importlib.util,io,json,tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('upload_helper','/helper.py');h=importlib.util.module_from_spec(spec);spec.loader.exec_module(h)
ENV={name:'synthetic-only-'+name+'-0123456789' for name in h.SECRET_NAMES}

class FakeApi:
 endpoint='https://huggingface.co';token='synthetic-not-real'
 def __init__(self,plan,fail=None):self.plan=plan;self.fail=fail;self.calls=[];self.additions=[];self.created=False
 def whoami(self):self.calls.append('identity');return {'name':'dylowisp'}
 def create(self,api,repo,**kwargs):
  self.calls.append('create');assert kwargs=={'repo_type':self.plan['repo_type'],'private':True,'exist_ok':False}
  directory=Path(self.plan['journal_root'])/repo.split('/')[1];assert list(directory.glob('*create-intent.json'))
  self.created=True
  if self.fail=='create':raise TimeoutError('synthetic request effect ambiguous')
 def _build_hf_headers(self,token):return {'authorization':'synthetic-only'}
 def create_commit(self,**kwargs):
  self.calls.append('upload');assert kwargs['parent_commit']=='1'*40
  directory=Path(self.plan['journal_root'])/self.plan['repo_id'].split('/')[1];assert list(directory.glob('*upload-intent.json'))
  self.additions=kwargs['operations']
  if self.fail=='upload':raise TimeoutError('synthetic commit effect ambiguous')
  return SimpleNamespace(oid='2'*40)
 def repo_info(self,*a,**kwargs):
  self.calls.append('info')
  initial=not self.additions
  rows=[]
  for item in self.additions:
   raw=Path(item.path_or_fileobj).read_bytes();rows.append(SimpleNamespace(rfilename=item.path_in_repo,size=len(raw),blob_id=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest(),lfs=None))
  return SimpleNamespace(private=True,sha=('1' if initial else '2')*40,siblings=rows)

class Tests(unittest.TestCase):
 def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
 def prepare(self,repo='dylowisp/ledgerpe-halo-contrastive-incidents'):
  source=self.root/'source';source.mkdir();(source/'README.md').write_text('LedgerPe experimental study for the White Circle Halo Competition. Not selected.')
  (source/'data.json').write_text('{"fixture":true}')
  manifest=self.root/'manifest.json';manifest.write_text(json.dumps({'files':{p.name:{'bytes':p.stat().st_size,'sha256':h.sha(p.read_bytes())} for p in source.iterdir()}}))
  evidence=self.root/'evidence.json';evidence.write_text('{"synthetic_test_evidence":true}')
  return h.prepare(repo,source,manifest,self.root/'snapshot',self.root/'journal',evidence,None,ENV)
 def test_only_three_new_repos_and_all_seven_values(self):
  with self.assertRaises(ValueError):h.prepare('dylowisp/ledgerpe-gemma4-halo-mixed-500',self.root,self.root/'x',self.root/'new',self.root/'journal',None,None,ENV)
  with self.assertRaises(ValueError):h.configured_secrets({k:v for k,v in ENV.items() if k!='GH_TOKEN'})
  self.assertEqual(len(h.configured_secrets(ENV)),7)
 def test_raw_gzip_and_nested_magic_archives_reject_every_secret(self):
  secrets=h.configured_secrets(ENV)
  for index,value in enumerate(secrets):
   p=self.root/f'raw-{index}.bin';p.write_bytes(b'prefix'+value+b'suffix')
   with self.assertRaises(ValueError):h.scan_file(p,secrets)
   p=self.root/f'zip-{index}.zip'
   with zipfile.ZipFile(p,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('trace.bin',gzip.compress(value))
   with self.assertRaises(ValueError):h.scan_file(p,secrets)
  buffer=io.BytesIO()
  with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('secret.txt',secrets[0])
  prefixed=self.root/'prefixed.bin';prefixed.write_bytes(b'prefix'+buffer.getvalue())
  with self.assertRaises(ValueError):h.scan_file(prefixed,secrets)
  clean=self.root/'clean.gz';clean.write_bytes(gzip.compress(b'ordinary clean data'));h.scan_file(clean,secrets)
  deep=self.root/'deep.bin';data=b'clean'
  for _ in range(5):data=gzip.compress(data)
  deep.write_bytes(data)
  with self.assertRaises(ValueError):h.scan_file(deep,secrets)
 def test_exact_manifest_symlinks_and_snapshot_mutation_reject(self):
  plan=self.prepare();folder=Path(plan['folder']);(folder/'data.json').write_text('mutated')
  api=FakeApi(plan)
  with self.assertRaises(ValueError):h.submit(plan,plan['sha256'],ENV,api,SimpleNamespace,creator=api.create)
  self.assertEqual(api.calls,[])
  p=self.root/'link';p.symlink_to(folder/'README.md')
  with self.assertRaises(ValueError):h.scan_file(p,h.configured_secrets(ENV))
 def test_success_is_private_parent_bound_and_never_selects_or_modifies_old_assets(self):
  plan=self.prepare();api=FakeApi(plan)
  result=h.submit(plan,plan['sha256'],ENV,api,SimpleNamespace,creator=api.create)
  self.assertEqual(result['revision'],'2'*40);self.assertTrue(result['private']);self.assertEqual(result['selection_effect'],'none');self.assertFalse(result['existing_repositories_modified'])
  journal=Path(result['journal']);self.assertTrue((journal/'receipt.json').exists())
  calls=list(api.calls)
  with self.assertRaises(FileExistsError):h.submit(plan,plan['sha256'],ENV,api,SimpleNamespace,creator=api.create)
  self.assertEqual(calls,api.calls)
 def test_partial_remote_effect_is_durable_and_cannot_be_retried(self):
  for phase in ('create','upload'):
   with self.subTest(phase=phase),tempfile.TemporaryDirectory() as tmp:
    old=self.root;self.root=Path(tmp);plan=self.prepare();self.root=old;api=FakeApi(plan,phase)
    with self.assertRaises(TimeoutError):h.submit(plan,plan['sha256'],ENV,api,SimpleNamespace,creator=api.create)
    directory=Path(plan['journal_root'])/plan['repo_id'].split('/')[1];self.assertTrue(list(directory.glob('*'+phase+'-intent.json')));self.assertTrue(list(directory.glob('*'+phase+'-failed-or-unknown.json')));self.assertFalse((directory/'receipt.json').exists())
    calls=list(api.calls)
    with self.assertRaises(FileExistsError):h.submit(plan,plan['sha256'],ENV,api,SimpleNamespace,creator=api.create)
    self.assertEqual(calls,api.calls)
 def test_single_create_post_has_no_redirect_retry_or_existing_repo_fallback(self):
  calls=[];api=SimpleNamespace(endpoint='https://huggingface.co',token='synthetic-only',_build_hf_headers=lambda **k:{'authorization':'synthetic-only'})
  def post(*a,**kwargs):calls.append((a,kwargs));return SimpleNamespace(status_code=409)
  with self.assertRaises(ValueError):h.single_create_private_repo(api,'dylowisp/ledgerpe-halo-evaluation-v2',repo_type='dataset',private=True,exist_ok=False,post=post)
  self.assertEqual(len(calls),1);self.assertFalse(calls[0][1]['follow_redirects']);self.assertEqual(calls[0][1]['timeout'],30);self.assertEqual(calls[0][1]['json']['visibility'],'private')
 def test_model_prepare_refuses_uncompleted_or_unbound_checkpoint(self):
  with self.assertRaises(ValueError):self.prepare('dylowisp/ledgerpe-gemma4-halo-contrastive-500')
 def test_model_snapshot_is_bound_to_the_completed_adapter_even_when_unselected(self):
  source=self.root/'model';source.mkdir();(source/'README.md').write_text('LedgerPe experimental model for Halo Competition. Not selected.')
  (source/'adapter_model.safetensors').write_bytes(b'explicit synthetic fixture weights');(source/'adapter_config.json').write_text('{}')
  records={p.name:{'bytes':p.stat().st_size,'sha256':h.sha(p.read_bytes())} for p in source.iterdir()}
  manifest=self.root/'model-manifest.json';manifest.write_text(json.dumps({'files':records}))
  checkpoint={'files':{name:records[name] for name in ('adapter_config.json','adapter_model.safetensors')}};checkpoint['sha256']=h.sha(json.dumps(checkpoint['files'],sort_keys=True).encode())
  cp=self.root/'checkpoint.json';cp.write_text(json.dumps(checkpoint));evidence=self.root/'completed.json';evidence.write_text(json.dumps({'status':'complete_review','training_verified':True,'export_plan_inputs_ready':True,'run_name':'ledgerpe-contrastive-500-v2','global_step':500,'resume_from_step':499,'native_runtime_proof_rows':3238,'training_source_sha256':'7b3f44905d0ac24b226edf9ab64ddfa5729940f5608ffc33340776ce64eaa5f3','checkpoint_inventory_sha256':checkpoint['sha256']}))
  plan=h.prepare('dylowisp/ledgerpe-gemma4-halo-contrastive-500',source,manifest,self.root/'model-snapshot',self.root/'journal',evidence,cp,ENV)
  self.assertEqual(plan['artifact_role'],'experimental_not_selected');self.assertEqual(plan['files']['adapter_model.safetensors']['sha256'],checkpoint['files']['adapter_model.safetensors']['sha256'])
 def test_endpoint_and_expansion_caps_fail_without_provider_calls(self):
  plan=self.prepare();api=FakeApi(plan);api.endpoint='https://example.invalid'
  with self.assertRaises(ValueError):h.submit(plan,plan['sha256'],ENV,api,SimpleNamespace,creator=api.create)
  self.assertEqual(api.calls,[])
  p=self.root/'small.gz';p.write_bytes(gzip.compress(b'z'*100))
  with patch.object(h,'MAX_EXPANDED',32),self.assertRaises(ValueError):h.scan_file(p,h.configured_secrets(ENV))
 def test_stock_pytorch_hidden_archive_metadata_are_accepted_and_all_bytes_scanned(self):
  p=self.root/'optimizer.pt'
  hidden={'optimizer/.format_version':b'1','optimizer/.storage_alignment':b'64','optimizer/.data/serialization_id':b'0123456789'}
  with zipfile.ZipFile(p,'w',zipfile.ZIP_STORED) as archive:
   for name,raw in hidden.items():archive.writestr(name,raw)
   for index in range(463):archive.writestr(f'optimizer/data/{index}',b'explicit synthetic tensor fixture')
  self.assertEqual(len(zipfile.ZipFile(p).infolist()),466)
  h.scan_file(p,h.configured_secrets(ENV))
  for name in hidden:
   bad=self.root/('credential-'+name.split('/')[-1]+'.pt')
   with zipfile.ZipFile(bad,'w',zipfile.ZIP_DEFLATED) as archive:archive.writestr(name,ENV['GH_TOKEN'].encode())
   with self.subTest(name=name),self.assertRaises(ValueError):h.scan_file(bad,h.configured_secrets(ENV))
 def test_archive_path_guard_allows_hidden_names_but_rejects_escape_links_and_noncanonical_parts(self):
  for name in ('optimizer/.format_version','optimizer/.data/serialization_id','archive/_private/.metadata'):
   h.safe_archive_name(name)
  for name in ('../escape','optimizer/../escape','/absolute','C:/absolute','optimizer\\escape','optimizer//data','optimizer/./data','optimizer/','optimizer/..','optimizer/'+('x'*129),'optimizer/secret\nvalue'):
   with self.subTest(name=name),self.assertRaises(ValueError):h.safe_archive_name(name)
  bad=self.root/'linked.zip'
  with zipfile.ZipFile(bad,'w') as archive:
   entry=zipfile.ZipInfo('optimizer/.data/link');entry.create_system=3;entry.external_attr=0o120777<<16;archive.writestr(entry,'target')
  with self.assertRaises(ValueError):h.scan_file(bad,h.configured_secrets(ENV))
 def test_stage_paths_accept_normal_leading_underscore_python_names(self):
  for name in ('runtime/competition/ledgerpay/__init__.py','runtime/_package/_module.py','_metadata.json'):
   self.assertEqual(str(h.safe_name(name)),name)
  root=self.root/'python-stage';(root/'runtime/competition/ledgerpay').mkdir(parents=True)
  (root/'README.md').write_text('LedgerPe experimental Halo Competition source fixture')
  (root/'runtime/competition/ledgerpay/__init__.py').write_text('"""Package fixture."""')
  records=h.scan_tree(root,h.configured_secrets(ENV));self.assertIn('runtime/competition/ledgerpay/__init__.py',records)
 def test_stage_paths_still_reject_hidden_env_absolute_traversal_and_symlink(self):
  for name in ('.env','runtime/.env','runtime/.private/file.py','/absolute/__init__.py','runtime/../escape.py','runtime//__init__.py'):
   with self.subTest(name=name),self.assertRaises(ValueError):h.safe_name(name)
  root=self.root/'hidden-stage';root.mkdir();(root/'README.md').write_text('LedgerPe experimental Halo Competition source fixture');(root/'.env').write_text('fixture')
  with self.assertRaises(ValueError):h.scan_tree(root,h.configured_secrets(ENV))
 def test_evidence_snapshot_uses_exact_bytes_that_were_validated(self):
  original=h.load_document
  def load(path,cap=4*1024**2):
   raw,document=original(path,cap)
   if path.name=='evidence.json':path.write_text('{"changed_after_validation":true}')
   return raw,document
  with patch.object(h,'load_document',side_effect=load):plan=self.prepare()
  copied=Path(plan['snapshot'])/'evidence/study-review.json'
  self.assertEqual(json.loads(copied.read_text()),{'synthetic_test_evidence':True})

if __name__=='__main__':unittest.main()
