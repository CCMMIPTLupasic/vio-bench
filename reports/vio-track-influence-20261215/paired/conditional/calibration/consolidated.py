"""Audit protocol, common timestamps, resource usage and failed launches."""
import json,io,zipfile,sys,csv,hashlib
import numpy as np
from pathlib import Path
from analyze_run import metrics
def audit(archive):
 with zipfile.ZipFile(archive) as z:
  assert z.testzip() is None
  rows=[];clocks={};runs=set();failures=[];tasks=set()
  for f in sorted(z.namelist()):
   if not f.endswith('/state.json'):continue
   p=f.rsplit('/',1)[0]+'/'
   c=p.split('/')[0]
   a=json.loads(z.read(f));name=a['variant']
   if a['status']=='failed':
    failures.append([f,a.get('task'),a.get('error')]);continue
   if a['status']!='done':continue
   ds=a['ds']
   assert int(c[1:])>=2 and int(c[1:]) not in (8,9,10)
   protocol=json.loads(z.read(p+'protocol.json'))
   with zipfile.ZipFile(c+'.zip') as source:
    assert z.read(c+'/jobs.json')==source.read('jobs.json')
    assert z.read(c+'/modes.json')==source.read('modes.json')
    for file,h in protocol['plumbing'].items():
     assert hashlib.sha256(source.read(file)).hexdigest()==h
   assert a['task'] not in tasks
   tasks.add(a['task'])
   assert (c,name) not in runs
   runs.add((c,name))
   q=np.loadtxt(io.BytesIO(z.read(p+'live.txt')))
   assert q.shape[1]==10 and np.isfinite(q).all()
   if ds in clocks:np.testing.assert_allclose(q[:,0],clocks[ds],atol=1.e-7,rtol=0.)
   else:clocks[ds]=q[:,0]
   assert np.all(q[:,8]>=np.arange(len(q)))
   a0=np.load(io.BytesIO(z.read(p+'arrival.npy')))
   assert len(a0)==a['n']
   np.testing.assert_allclose(len(a0)/(a0[-1,3]-a0[0,2]),a['fps'],rtol=1.e-6)
   b=np.loadtxt(io.BytesIO(z.read(p+'offset.txt')))
   assert np.all(np.isfinite(b))
   if name.startswith(('singleMetric','singleFeed','singleField')) or c in ['c21','c22','c23','c24','c25','c26']:
    k=b[:,0].astype(int)
    assert np.all((k>=0)&(k<len(a0)))
    np.testing.assert_allclose(a0[k,0],b[:,3],rtol=0.,atol=1e-6)
   if name.startswith('singleFeed'):assert (b[:,5]<b[:,0]).all()
   item=metrics(z,f);item.update(input_frames=a['n'],poses=len(q),matched_fraction=item['n']/len(q),stream_hz=1./np.median(np.diff(a0[:,0])))
   rows.append(item)
  print('passed',len(rows),'unique tasks',len(tasks),'matched clocks',[(d,len(t)) for d,t in clocks.items()],'failures',len(failures))
  expected={}
  for k in range(1,35):
   file=Path('c'+str(k)+'.zip')
   if not file.exists():continue
   with zipfile.ZipFile(file) as s:expected[k]=len(json.loads(s.read('jobs.json')))
  print('unfinished',[(k,v-sum(r['run']=='c'+str(k) for r in rows)) for k,v in expected.items() if k not in [1,8,9,10] and v!=sum(r['run']=='c'+str(k) for r in rows)])
  Path('failures.json').write_text(json.dumps(failures,indent=2))
  with open('validated.csv','w') as stream:
   w=csv.DictWriter(stream,rows[0].keys());w.writeheader();w.writerows(rows)
if __name__=='__main__':audit(sys.argv[1])
