"""Anonymous bounded pinned-body verification of three actual public HF updates."""
import hashlib
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

OUT = Path('/tmp/ledgerpe-v2-anonymous-updates-r1')
MAX_TOTAL = 192 * 1024**2
MAX_FILE = 64 * 1024**2
SECRET_NAMES = ('OPENROUTER_API_KEY','WHITECIRCLE_API_KEY','MODAL_CREDIT_CODE','MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','HF_TOKEN','GH_TOKEN')


def need(value, message):
    if not value: raise ValueError(message)


def sha(raw): return hashlib.sha256(raw).hexdigest()


def blob(raw): return hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()


def hosts(url):
    parsed = urlsplit(url);host=parsed.hostname or ''
    need(parsed.scheme=='https' and parsed.username is None and parsed.password is None and parsed.port in (443,None) and not parsed.fragment and (host=='huggingface.co' or host.endswith('.huggingface.co') or host.endswith('.hf.co')), 'Only official HF HTTPS redirects allowed')


class Redirects(HTTPRedirectHandler):
    def __init__(self):self.count=0
    def redirect_request(self,request,response,code,message,headers,newurl):
        hosts(newurl);self.count+=1;need(self.count<=5,'Redirect bound exceeded')
        return super().redirect_request(request,response,code,message,headers,newurl)


def get(url,expected_size,*,target=None):
    need(0<=expected_size<=MAX_FILE,'Per-file bound exceeded');hosts(url)
    request=Request(url,headers={'Accept-Encoding':'identity','User-Agent':'LedgerPe-anonymous-pinned-verification/2'})
    need(not any(name.lower()=='authorization' for name,_ in request.header_items()),'Authorization header forbidden')
    handler=Redirects();started=time.monotonic();sha256=hashlib.sha256();git=None;received=0
    if target is not None:
        target.parent.mkdir(parents=True,exist_ok=True);partial=target.with_name(target.name+'.partial');stream=partial.open('xb')
        git=hashlib.sha1(b'blob '+str(expected_size).encode()+b'\0')
    else:stream=None;parts=[]
    try:
        with build_opener(handler).open(request,timeout=60) as response:
            hosts(response.geturl());need(response.status==200,'Non-200 response');final_host=urlsplit(response.geturl()).hostname
            while chunk:=response.read(min(65536,expected_size+1-received)):
                received+=len(chunk);need(received<=expected_size and time.monotonic()-started<=240,'Body byte/time bound exceeded')
                sha256.update(chunk)
                if stream:stream.write(chunk);git.update(chunk)
                else:parts.append(chunk)
        if stream:
            stream.close();need(received==expected_size,'Incomplete body');partial.rename(target)
        return {'bytes':received,'sha256':sha256.hexdigest(),'git_blob_sha1':git.hexdigest() if git else None,'redirect_count':handler.count,'final_host':final_host}, None if stream else b''.join(parts)
    finally:
        if stream and not stream.closed:stream.close()


def metadata(value):
    result={}
    for row in value['siblings']:
        lfs=row.get('lfs');lfs_sha=None
        if lfs is not None:
            lfs_sha=lfs.get('sha256',lfs.get('oid'))
            need(isinstance(lfs_sha,str) and len(lfs_sha)==64,'LFS metadata SHA missing')
            if 'sha256' in lfs and 'oid' in lfs:need(lfs['sha256']==lfs['oid'],'LFS SHA fields disagree')
        result[row['rfilename']]={'bytes':row['size'],'git_blob_sha1':row['blobId'],'lfs_sha256':lfs_sha}
    return result


def load(path):return json.loads(Path(path).read_bytes())


def main():
    need(not OUT.exists(),'Preserve earlier verification outputs');OUT.mkdir()
    need(all(not os.environ.get(name) for name in SECRET_NAMES),'Credential environment values must be absent')
    entries=[]
    for role,repo,kind,revision,snapshot,published in (
        ('training','dylowisp/ledgerpe-halo-contrastive-incidents','dataset','91dc125644ec81e22679ccbc923f560cef6c0dfe','/tmp/ledgerpe-v2-hf-training-upload-snapshot-r3/plan.json','/tmp/ledgerpe-v2-hf-training-publication.stdout'),
        ('rejected-model','dylowisp/ledgerpe-gemma4-halo-contrastive-500','model','ad36541d8ed92bff9ecace2953bd0c0d8d5364ca','/tmp/ledgerpe-v2-hf-model-upload-snapshot-r4/plan.json','/tmp/ledgerpe-v2-hf-model-publication.stdout')):
        plan,pub=load(snapshot),load(published)
        need(plan['repo_id']==pub['repo_id']==repo and pub['revision']==revision and pub['private_after'] is False,'Reviewed publication identity differs')
        need(set(pub['files'])==set(plan['files'])|{'.gitattributes'},'Published file roster differs from staged snapshot')
        for name,record in plan['files'].items():
            observed=pub['files'][name];need(observed['bytes']==record['bytes'] and (observed['lfs_sha256']==record['sha256'] if observed['lfs_sha256'] else observed['git_blob_sha1']==record['git_blob_sha1']),'Published stage file identity differs')
        entries.append({'role':role,'repo':repo,'kind':kind,'revision':revision,'expected_metadata':pub['files'],'staged_files':plan['files'],'body_names':sorted(pub['files']),'local_bindings':{snapshot:sha(Path(snapshot).read_bytes()),published:sha(Path(published).read_bytes())}})
    prior=load('/tmp/ledgerpe-v2-current-model-card-parent-inventory.json');expected=dict(prior['files']);card=Path('/tmp/ledgerpe-current-model-disclosure-stage-r1/README.md').read_bytes()
    expected['README.md']={'bytes':len(card),'git_blob_sha1':blob(card),'lfs_sha256':None}
    entries.append({'role':'current-model-card','repo':'dylowisp/ledgerpe-gemma4-halo-mixed-500','kind':'model','revision':'b40e92db6b7c70d1d560ecf8c2f9e3a343132e67','expected_metadata':expected,'staged_files':{'README.md':{'bytes':len(card),'sha256':sha(card),'git_blob_sha1':blob(card)}},'body_names':['README.md'],'local_bindings':{'parent_inventory_sha256':sha(Path('/tmp/ledgerpe-v2-current-model-card-parent-inventory.json').read_bytes()),'staged_readme_sha256':sha(card)}})
    need(sum(row['expected_metadata'][name]['bytes'] for row in entries for name in row['body_names'])<=MAX_TOTAL,'Total body bound exceeded')
    receipt={'schema':1,'status':'running','scope':'anonymous pinned public metadata and body verification; no model-quality calls','credentials_in_environment':False,'authorization_headers_sent':False,'provider_mutations':0,'model_calls':0,'max_file_bytes':MAX_FILE,'max_total_download_bytes':MAX_TOTAL,'assets':[]}
    try:
        for item in entries:
            record={key:item[key] for key in ('role','repo','kind','revision','local_bindings')};record.update(status='running',bodies={});receipt['assets'].append(record)
            api='datasets' if item['kind']=='dataset' else 'models'
            _,raw=get(f"https://huggingface.co/api/{api}/{item['repo']}/revision/{item['revision']}?blobs=true",2*1024**2)
            info=json.loads(raw);need(info['sha']==item['revision'] and info['private'] is False,'Anonymous pinned public metadata differs')
            observed=metadata(info);need(observed==item['expected_metadata'],'Anonymous complete metadata inventory differs')
            (OUT/item['role']).mkdir();(OUT/item['role']/'anonymous-api-metadata.json').write_bytes(raw)
            record.update(metadata_file_count=len(observed),lfs_metadata_count=sum(x['lfs_sha256'] is not None for x in observed.values()),metadata_sha256=sha(raw),metadata_verified=True)
            for name in item['body_names']:
                expected=observed[name];target=OUT/'bodies'/item['role']/name
                prefix='datasets/' if item['kind']=='dataset' else ''
                result,_=get(f"https://huggingface.co/{prefix}{item['repo']}/resolve/{item['revision']}/{quote(name,safe='/')}",expected['bytes'],target=target)
                need(result['sha256']==expected['lfs_sha256'] if expected['lfs_sha256'] else result['git_blob_sha1']==expected['git_blob_sha1'],'Anonymous body differs from public metadata')
                if name in item['staged_files']:need(result['sha256']==item['staged_files'][name]['sha256'],'Anonymous body differs from staged SHA256')
                record['bodies'][name]=result
                print(json.dumps({'role':item['role'],'verified_bodies':len(record['bodies']),'planned_bodies':len(item['body_names'])}),flush=True)
            record.update(status='passed',body_count=len(record['bodies']),body_bytes=sum(x['bytes'] for x in record['bodies'].values()),all_repository_bodies_downloaded=len(record['bodies'])==len(observed))
        receipt.update(status='passed',checked_at_utc=datetime.now(UTC).isoformat(),metadata_file_records=sum(x['metadata_file_count'] for x in receipt['assets']),verified_body_count=sum(x['body_count'] for x in receipt['assets']),verified_body_bytes=sum(x['body_bytes'] for x in receipt['assets']))
    except BaseException as exc:
        receipt.update(status='failed',failure_type=type(exc).__name__);raise
    finally:
        (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    print(json.dumps({key:receipt[key] for key in ('status','metadata_file_records','verified_body_count','verified_body_bytes')}),flush=True)


if __name__=='__main__':main()
