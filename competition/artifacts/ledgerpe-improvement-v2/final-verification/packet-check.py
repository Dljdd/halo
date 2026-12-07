import pathlib,json,yaml,hashlib
r=pathlib.Path('/workspace');s=(r/'competition/submission.yaml').read_text();v=yaml.safe_load(s);old=yaml.safe_load(pathlib.Path('/local/ledgerpe-final-original-manifest.yaml').read_text());t=yaml.safe_load(pathlib.Path('/local/ledgerpe-final-template.yaml').read_text())
def check(a,b,path=''):
 assert type(a)==type(b) or a is None or (type(a)in(int,float) and type(b)in(int,float)),path
 if isinstance(a,dict):
  if path=='extra':assert all(type(x)is str for x in b.values());return
  assert set(a)==set(b),path
  for k in a:check(a[k],b[k],(path+'.'+k).strip('.'))
 elif isinstance(a,list) and a:
  for row in b:check(a[0],row,path+'[]')
check(t,v)
assert v['result']['points'][:212]==old['result']['points'] and len(v['result']['points'])==273
assert v['run']==old['run'] and v['finetune']==old['finetune'];assert v['finetune']['post']=='' and v['final_review'] is False
for k in ['baseline','value','unit','repeats','seed']:assert v['result'].get(k)==old['result'].get(k),k
node=yaml.compose(s);extra=next(val for key,val in node.value if key.value=='extra');assert all(val.style in ('"',"'") for key,val in extra.value)
writeup=(r/'competition/WRITEUP.md').read_bytes();html=(r/'competition/writeup/index.html').read_bytes();assert hashlib.sha256(writeup).hexdigest()==v['extra']['writeup_markdown_sha256'];assert hashlib.sha256(html).hexdigest()==v['extra']['writeup_html_sha256'];assert v['extra']['writeup_revision']=='9f1095b5748edcfc78da76ccb103671a9c8dd0dd'
print(json.dumps({'status':'passed','historical_points_preserved':212,'total_points':273,'template_keys_types':True,'quoted_extra_values':True,'original_run_and_finetune_unchanged':True,'writeup_pins_match':True,'x_url_pending':True,'final_review':False},sort_keys=True))
