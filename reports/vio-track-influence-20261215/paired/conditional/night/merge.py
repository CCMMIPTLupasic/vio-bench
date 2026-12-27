import zipfile,json
from pathlib import Path
seen=set()
with zipfile.ZipFile('complete.zip','w',zipfile.ZIP_DEFLATED) as w:
 for f in ['pilot10.zip','latest.zip']:
  with zipfile.ZipFile(f) as z:
   assert z.testzip() is None
   for key in z.namelist():
    batch=int(key.split('/')[0][1:])
    if (batch<36)!=(f=='pilot10.zip'):continue
    if key.endswith('/state.json'):
     state=json.loads(z.read(key))
     assert state['status']=='done'
     ident=batch,state['ds'],state['variant']
     assert ident not in seen
     seen.add(ident)
    w.writestr(key,z.read(key))
expected=set()
for k in range(1,47):
 with zipfile.ZipFile('n'+str(k)+'.zip') as z:
  for ds,m in json.loads(z.read('jobs.json')):expected.add((k,ds,m))
print(len(seen),'observed',len(expected),'expected',expected-seen,seen-expected)
assert seen==expected
