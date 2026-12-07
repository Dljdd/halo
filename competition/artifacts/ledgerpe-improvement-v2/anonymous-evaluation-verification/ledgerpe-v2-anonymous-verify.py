"""Anonymous immutable evaluation download, followed by offline clean-checkout preflights."""
import argparse
import hashlib
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

REPO = 'dylowisp/ledgerpe-halo-evaluation-v2'
PLAN_SHA = '81e588be3563b4216fc1ff9a1209f9743caea368c8f90d70dd1fb52e4bf96700'
CANONICAL_PLAN_SHA = 'b9bda213d1f2cb9381d0ca161483132c97195ba051eb1aa9bbad3d4c9847da9e'
BASE_COMMIT = 'f08583f65e4bb927f0f3d61d6d16daaa01ef7824'
MAX_TOTAL = 32 * 1024**2

def need(value, text):
    if not value:
        raise ValueError(text)
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def save(path,value):path.write_text(json.dumps(value,sort_keys=True,indent=2)+'\n')
def safe_name(name):
    return isinstance(name,str) and name==PurePosixPath(name).as_posix() and not name.startswith('/') and '..' not in PurePosixPath(name).parts and all(p not in ('','.') for p in name.split('/'))
def fresh(path):
    need(path.is_absolute() and path.resolve()==path and not path.exists(),'Use a fresh absolute directory without aliases')
    path.mkdir(parents=True)
def plan_at(path):
    need(path.is_file() and not path.is_symlink() and path.stat().st_size<1024**2,'Use the bounded reviewed snapshot plan')
    raw=path.read_bytes(); need(sha(raw)==PLAN_SHA,'Reviewed snapshot plan bytes changed'); plan=json.loads(raw)
    need(plan['sha256']==CANONICAL_PLAN_SHA and sha(canonical({k:v for k,v in plan.items() if k!='sha256'}))==CANONICAL_PLAN_SHA,'Reviewed canonical upload plan changed')
    files=plan['files']; need(plan['repo_id']==REPO and plan['repo_type']=='dataset' and len(files)==121,'Unexpected evaluation payload')
    need(all(safe_name(n) and n!='.gitattributes' and type(r['bytes']) is int and 0<=r['bytes']<=8*1024**2 and re.fullmatch('[0-9a-f]{64}',r['sha256']) for n,r in files.items()),'Unsafe payload descriptor')
    need(sum(x['bytes'] for x in files.values())<MAX_TOTAL,'Evaluation payload is unexpectedly large')
    return plan,raw

class Redirects(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        parsed=urlsplit(newurl)
        need(parsed.scheme=='https' and parsed.username is None and parsed.password is None and (parsed.hostname=='huggingface.co' or parsed.hostname.endswith(('.huggingface.co','.hf.co'))),'Unexpected anonymous download redirect host')
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def request(url, maximum):
    opener=build_opener(Redirects())
    with opener.open(Request(url,headers={'User-Agent':'ledgerpe-anonymous-verifier/1','Accept-Encoding':'identity'}),timeout=45) as response:
        need(response.status==200,'Anonymous download did not return200')
        raw=response.read(maximum+1)
        need(len(raw)<=maximum,'Anonymous response exceeded its bound')
        return raw

def remote_files(info,revision,files):
    need(info.get('sha')==revision and info.get('private') is False,'The exact revision must be publicly readable')
    siblings=info.get('siblings'); need(isinstance(siblings,list) and len(siblings)==122,'Remote repository must have exactly121 payload files plus attributes')
    entries={}
    for row in siblings:
        name=row.get('rfilename'); need(safe_name(name) and name not in entries,'Unsafe or duplicate remote filename'); entries[name]=row
    need(set(entries)==set(files)|{'.gitattributes'},'Public remote filename set differs from the reviewed payload')
    for name,row in entries.items():
        expected=files.get(name); size=row.get('size'); need(type(size) is int and 0<=size<MAX_TOTAL,'Remote file metadata must include bounded sizes')
        lfs=row.get('lfs'); need(lfs is None or isinstance(lfs,dict),'Malformed remote LFS metadata')
        if expected:
            need(size==expected['bytes'],'Remote size differs from reviewed payload')
            need(lfs.get('sha256')==expected['sha256'] if lfs else row.get('blobId')==expected['git_blob_sha1'],'Remote object hash differs from reviewed payload')
        else:
            need(size<=65536 and not lfs and re.fullmatch('[0-9a-f]{40}',row.get('blobId','')),'Attributes must be a bounded ordinary Git file')
    return entries

def download(plan_path,revision,output,fetch=request):
    need(re.fullmatch('[0-9a-f]{40}',revision) is not None,'Use the exact immutable public revision')
    plan,raw=plan_at(plan_path); fresh(output); payload=output/'payload'; payload.mkdir()
    receipt={'schema':1,'status':'downloading','repo_id':REPO,'revision':revision,'anonymous':True,'authorization_headers':False,'implicit_tokens':False,'source_plan_file_sha256':PLAN_SHA,'source_plan_canonical_sha256':CANONICAL_PLAN_SHA,'started_at_utc':datetime.now(UTC).isoformat(),'model_calls':0,'provider_writes':0,'files':{}}
    (output/'reviewed-upload-plan.json').write_bytes(raw)
    try:
        url=f'https://huggingface.co/api/datasets/{REPO}/revision/{revision}?blobs=true'
        info=json.loads(fetch(url,4*1024**2)); entries=remote_files(info,revision,plan['files'])
        save(output/'public-file-metadata.json',{'sha':info['sha'],'private':info['private'],'siblings':list(entries.values())})
        def one(name):
            row=entries[name]; size=row['size']; target=payload/name; target.parent.mkdir(parents=True,exist_ok=True)
            content=fetch(f'https://huggingface.co/datasets/{REPO}/resolve/{revision}/{quote(name,safe="/")}',size)
            need(len(content)==size,'Anonymous file length differs from immutable metadata')
            record={'bytes':size,'sha256':sha(content),'git_blob_sha1':hashlib.sha1(f'blob {size}\0'.encode()+content).hexdigest()}
            expected=plan['files'].get(name)
            need(record['sha256']==expected['sha256'] if expected else record['git_blob_sha1']==row['blobId'],'Anonymous payload hash differs')
            target.write_bytes(content)
            return name,record
        with ThreadPoolExecutor(max_workers=4) as pool:
            for name,record in pool.map(one,sorted(entries)):
                receipt['files'][name]=record
        need(len(receipt['files'])==122 and sum(r['bytes'] for r in receipt['files'].values())<MAX_TOTAL,'Incomplete or oversized anonymous payload')
        receipt.update(status='passed',payload_file_count=121,server_attributes_file_count=1,total_bytes=sum(r['bytes'] for r in receipt['files'].values()))
    except BaseException as exc:
        receipt.update(status='failed',error_type=type(exc).__name__)
        raise
    finally:
        receipt['finished_at_utc']=datetime.now(UTC).isoformat(); receipt['verifier_source_sha256']=sha(Path(__file__).read_bytes()); save(output/'anonymous-download-review.json',receipt)
    return receipt

def run(command,log,cwd=None,timeout=120):
    with log.open('wb') as stream:
        subprocess.run(command,cwd=cwd,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=timeout)

def check(download_root,source_repo,submission_commit,output):
    need(re.fullmatch('[0-9a-f]{40}',submission_commit) is not None,'Use an immutable submission commit')
    review=json.loads((download_root/'anonymous-download-review.json').read_text()); need(review['status']=='passed' and review['repo_id']==REPO and review['source_plan_file_sha256']==PLAN_SHA,'Require the complete anonymous verification receipt')
    plan,_=plan_at(download_root/'reviewed-upload-plan.json'); payload=download_root/'payload'
    need(set(p.relative_to(payload).as_posix() for p in payload.rglob('*') if p.is_file())==set(review['files']),'Downloaded payload file set changed')
    for name,row in review['files'].items():
        item=payload/name; need(not item.is_symlink() and item.stat().st_size==row['bytes'] and sha(item.read_bytes())==row['sha256'],'Downloaded bytes changed before offline checks')
        if name in plan['files']:need(row['sha256']==plan['files'][name]['sha256'],'Download receipt differs from reviewed snapshot')
    need(source_repo.is_absolute() and source_repo.is_dir() and (source_repo/'.git').exists(),'Use an existing local source checkout')
    docker_image=subprocess.check_output(['docker','image','inspect','python:3.12-slim','--format','{{.Id}}'],text=True).strip()
    need(re.fullmatch('sha256:[0-9a-f]{64}',docker_image) is not None,'Use an already cached immutable Python image')
    fresh(output); receipt={'schema':1,'status':'checking','anonymous_revision':review['revision'],'download_review_sha256':sha((download_root/'anonymous-download-review.json').read_bytes()),'network':'disabled_for_every_bootstrap_check','model_calls':0,'quality_measured':False,'checks':{}}
    try:
        for label,commit in (('base',BASE_COMMIT),('submission',submission_commit)):
            checkout=output/label; scratch=output/(label+'-scratch'); scratch.mkdir()
            run(['git','clone','--no-checkout','--shared','--no-hardlinks',str(source_repo),str(checkout)],output/(label+'-clone.log'))
            run(['git','-c','core.hooksPath=/dev/null','checkout','--detach',commit],output/(label+'-checkout.log'),cwd=checkout)
            command=['docker','run','--rm','--pull','never','--network','none','--read-only','--tmpfs','/tmp:rw,nosuid,size=64m','-v',str(checkout)+':/checkout:ro','-v',str(payload)+':/payload:ro','-v',str(scratch)+':/scratch','-w','/checkout',docker_image,'python','-I','-B','/payload/reproduce.py','run','--profile','ledgerpe-prospective-v2','--archive','/payload/ledgerpe-v2-evaluation-harness.zip','--sha256',plan['files']['ledgerpe-v2-evaluation-harness.zip']['sha256'],'--work-dir','/scratch/harness','--check-only']
            run(command,output/(label+'-check.log'),timeout=150)
            result=json.loads((scratch/'harness/bootstrap-receipt.json').read_text()); preflight=result['preflight']
            need(result['status']=='process_exited_zero' and result['scope']=='offline_prospective_test_contract_preflight' and preflight['case_count']==72 and preflight['case_evaluations']==216 and preflight['canary_question_count']==24 and preflight['canary_evaluations']==72 and preflight['inference_seeds']==[84001,84002,84003],'Offline bootstrap check differs from the frozen protocol')
            status=subprocess.check_output(['git','status','--porcelain'],cwd=checkout,text=True); need(status=='','Check mutated its clean checkout')
            receipt['checks'][label]={'commit':commit,'command':command,'status':'passed','bootstrap_receipt_sha256':sha((scratch/'harness/bootstrap-receipt.json').read_bytes()),'preflight':preflight,'status_after':status}
        receipt['status']='passed'
    except BaseException as exc:
        receipt.update(status='failed',error_type=type(exc).__name__);raise
    finally:save(output/'clean-check-review.json',receipt)
    return receipt

def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='mode',required=True)
    d=sub.add_parser('download'); d.add_argument('--plan',type=Path,required=True);d.add_argument('--revision',required=True);d.add_argument('--output',type=Path,required=True)
    c=sub.add_parser('check');c.add_argument('--download-root',type=Path,required=True);c.add_argument('--source-repo',type=Path,required=True);c.add_argument('--submission-commit',required=True);c.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); value=download(args.plan,args.revision,args.output) if args.mode=='download' else check(args.download_root,args.source_repo,args.submission_commit,args.output)
    print(json.dumps({'status':value['status'],'mode':args.mode,'output':str(args.output),'model_calls':0}))
if __name__=='__main__':main()
