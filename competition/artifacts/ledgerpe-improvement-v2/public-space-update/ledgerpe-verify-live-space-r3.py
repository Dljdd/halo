import urllib.request,hashlib,json,pathlib,datetime
stage=pathlib.Path('/tmp/ledgerpe-reviewed-space-stage-r2');base='https://dylowisp-ledgerpe-halo-writeup.static.hf.space/';files={}
creator='<script>window.huggingface={variables:{"SPACE_CREATOR_USER_ID":"6b12cbe08f9fd9997dd37215"}};</script>'
social='<meta property="og:title" content="LedgerPe competition writeup"><meta property="og:image" content="https://cdn-thumbnails.huggingface.co/social-thumbnails/spaces/dylowisp/ledgerpe-halo-writeup.png"><meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="https://cdn-thumbnails.huggingface.co/social-thumbnails/spaces/dylowisp/ledgerpe-halo-writeup.png">'
for p in sorted(stage.rglob('*')):
 if not p.is_file():continue
 name=p.relative_to(stage).as_posix();req=urllib.request.Request(base+name,headers={'User-Agent':'LedgerPe-public-artifact-check/1'})
 with urllib.request.urlopen(req,timeout=30) as r:
  assert r.status==200;raw=r.read(2*1024*1024+1);assert r.geturl().startswith(base)
 local=p.read_bytes();restored=raw;injections=[]
 if name.endswith('.html'):
  for needle,label in [(("<head>"+creator).encode(),'HF creator variable'),((social+'</head>').encode(),'HF social metadata')]:
   assert restored.count(needle)==1,name+' unknown/absent hosting injection'
   restored=restored.replace(needle,b'<head>' if label=='HF creator variable' else b'</head>',1);injections.append(label)
 assert restored==local,name+' authored content differs'
 files[name]={'live_bytes':len(raw),'live_sha256':hashlib.sha256(raw).hexdigest(),'authored_bytes':len(local),'authored_sha256':hashlib.sha256(local).hexdigest(),'status':200,'hosting_injections_removed_for_comparison':injections,'authored_content_exact':True}
v={'schema':1,'status':'passed','url':base,'demo_url':base+'demo/index.html','space_revision':'9f1095b5748edcfc78da76ccb103671a9c8dd0dd','anonymous':True,'auth_header':False,'all_seven_authored_contents_verified':True,'html_raw_byte_equivalence':False,'html_difference':'Only the two exact observed HF hosting insertions; authored HTML matches after removing those insertions. JS/CSS/Markdown exact raw bytes.','files':files,'model_calls':0,'provider_mutations':False,'checked_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
print(json.dumps(v,sort_keys=True,indent=2))
