import hashlib,json
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
repo='dylowisp/ledgerpe-gemma4-halo-mixed-500';rev='6984bb9e0a93e4f28997747448f2a9ea1f7f1361';api=HfApi(endpoint='https://huggingface.co',token=False);r=api.model_info(repo,revision=rev,files_metadata=True);head=api.model_info(repo);assert r.sha==head.sha==rev and r.private is False
p=Path(hf_hub_download(repo,'README.md',revision=rev,token=False,endpoint='https://huggingface.co'));raw=p.read_bytes();Path('/local/ledgerpe-v2-current-model-card-parent.md').write_bytes(raw)
files={}
for v in r.siblings:files[v.rfilename]={'bytes':v.size,'git_blob_sha1':v.blob_id,'lfs_sha256':v.lfs.sha256 if v.lfs else None}
record={'repository':repo,'revision':rev,'private':False,'files':files,'readme':{'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()},'authenticated':False,'provider_mutations':False};Path('/local/ledgerpe-v2-current-model-card-parent-inventory.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps({'revision':rev,'files':len(files),'readme':record['readme']}))
