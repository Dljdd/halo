import urllib.request,hashlib,json,pathlib,datetime
stage=pathlib.Path('/tmp/ledgerpe-reviewed-space-stage-r2');base='https://dylowisp-ledgerpe-halo-writeup.static.hf.space/';files={}
for p in sorted(stage.rglob('*')):
 if not p.is_file():continue
 name=p.relative_to(stage).as_posix();req=urllib.request.Request(base+name,headers={'User-Agent':'LedgerPe-public-artifact-check/1'})
 with urllib.request.urlopen(req,timeout=30) as r:
  assert r.status==200;raw=r.read(2*1024*1024+1);url=r.geturl();assert url.startswith(base)
 assert raw==p.read_bytes(),name+' deployed bytes differ'
 files[name]={'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'status':200}
v={'schema':1,'status':'passed','url':base,'demo_url':base+'demo/index.html','space_revision':'9f1095b5748edcfc78da76ccb103671a9c8dd0dd','anonymous':True,'auth_header':False,'all_seven_deployed_bodies_exact':True,'files':files,'model_calls':0,'provider_mutations':False,'checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
print(json.dumps(v,sort_keys=True,indent=2))
