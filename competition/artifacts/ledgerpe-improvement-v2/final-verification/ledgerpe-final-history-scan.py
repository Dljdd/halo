import subprocess,pathlib,os,hashlib,json,gzip,io,zipfile
repo=pathlib.Path('/workspace/halo-private');base='f08583f65e4b'
names=('HF_TOKEN','GH_TOKEN','MODAL_TOKEN_ID','MODAL_TOKEN_SECRET','MODAL_CREDIT_CODE','WHITECIRCLE_API_KEY','OPENROUTER_API_KEY')
secrets=[os.environ.get(x,'').encode() for x in names];assert all(len(x)>=8 for x in secrets)
def git(*a):return subprocess.check_output(['git','-C',str(repo),*a])
objects=git('rev-list','--objects',base+'..HEAD').splitlines();total=0;count=0;maximum=0;decoded=0

def scan(raw,depth=0):
 global decoded
 assert depth<12
 assert not any(s in raw for s in secrets),'configured credential found'
 if raw.startswith(b'\x1f\x8b'):
  body=gzip.decompress(raw);assert len(body)<100000000;decoded+=1;scan(body,depth+1)
 elif raw.startswith(b'PK\x03\x04'):
  with zipfile.ZipFile(io.BytesIO(raw)) as z:
   assert sum(i.file_size for i in z.infolist())<100000000
   for i in z.infolist():
    if not i.is_dir(): decoded+=1;scan(z.read(i),depth+1)
seen=set()
for row in objects:
 oid=row.split(b' ',1)[0].decode()
 if oid in seen:continue
 seen.add(oid)
 if git('cat-file','-t',oid).strip()!=b'blob':continue
 raw=git('cat-file','blob',oid);total+=len(raw);maximum=max(maximum,len(raw));count+=1;scan(raw)
for row in git('status','--porcelain','-z').split(b'\x00'):
 if not row:continue
 path=repo/os.fsdecode(row[3:])
 if path.is_file():scan(path.read_bytes())
 elif path.is_dir():
  for p in path.rglob('*'):
   if p.is_file():scan(p.read_bytes())
assert maximum<10000000 and total<100000000
v={'schema':1,'status':'passed','base':base,'head':git('rev-parse','HEAD').decode().strip(),'configured_values_scanned':7,'matches':0,'unique_changed_history_blobs':count,'changed_history_bytes':total,'maximum_blob_bytes':maximum,'nested_compressed_entries_scanned':decoded,'working_changes_scanned':True,'cash_or_provider_effects':False}
print(json.dumps(v,sort_keys=True))
