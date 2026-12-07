import json
from pathlib import Path
from huggingface_hub import HfApi
from huggingface_hub.errors import RepositoryNotFoundError
api=HfApi(endpoint='https://huggingface.co');assert api.whoami()['name']=='dylowisp';repo='dylowisp/ledgerpe-halo-evaluation-v2'
try:
 r=api.repo_info(repo,repo_type='dataset',files_metadata=True,timeout=30)
 record={'repo_id':repo,'exists':True,'private':r.private,'revision':r.sha,'files':{v.rfilename:{'bytes':v.size,'git_blob_sha1':v.blob_id,'lfs_sha256':v.lfs.sha256 if v.lfs else None}for v in r.siblings},'provider_mutations':False}
except RepositoryNotFoundError:
 record={'repo_id':repo,'exists':False,'provider_mutations':False}
Path('/local/ledgerpe-v2-hf-evaluation-existence-read-r1.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
