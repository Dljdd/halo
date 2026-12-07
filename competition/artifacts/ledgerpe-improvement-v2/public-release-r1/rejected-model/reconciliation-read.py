import json,hashlib
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
repo='dylowisp/ledgerpe-gemma4-halo-contrastive-500';revision='ad36541d8ed92bff9ecace2953bd0c0d8d5364ca';p=json.loads(Path('/local/ledgerpe-v2-hf-model-upload-snapshot-r4/plan.json').read_bytes());api=HfApi();assert api.whoami()['name']=='dylowisp'
r=api.repo_info(repo,repo_type='model',revision=revision,files_metadata=True);head=api.repo_info(repo,repo_type='model');s={x.rfilename:x for x in r.siblings};diff=[]
for name,e in p['files'].items():
 a=s.get(name)
 if a is None:diff.append({'name':name,'missing':True});continue
 lfs=getattr(a,'lfs',None);actual={'bytes':a.size,'lfs_sha256':getattr(lfs,'sha256',None)if lfs else None,'blob_id':a.blob_id};match=actual['bytes']==e['bytes']and(actual['lfs_sha256']==e['sha256']if actual['lfs_sha256']else actual['blob_id']==e['git_blob_sha1'])
 if not match:diff.append({'name':name,'expected':e,'actual':actual})
attrs={}
for label,rev in [('initial','4a53d5a3741e96bdb2ba13acc2d24120362b8158'),('uploaded',revision)]:
 path=Path(hf_hub_download(repo,'.gitattributes',revision=rev));raw=path.read_bytes();attrs[label]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'text':raw.decode()}
out={'repo_id':repo,'revision':r.sha,'main':head.sha,'private':r.private,'file_count':len(s),'extra_files':sorted(set(s)-set(p['files'])),'missing_files':sorted(set(p['files'])-set(s)),'file_mismatches':diff,'gitattributes':attrs,'provider_mutations':False,'model_calls':0}
Path('/local/ledgerpe-v2-hf-model-reconciliation-read-r1.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='gitattributes'}))
