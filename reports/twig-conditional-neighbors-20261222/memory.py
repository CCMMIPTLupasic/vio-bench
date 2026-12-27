"""Cross over two causal state histories, holding only the accumulated drift fixed."""
import numpy as np
from compare import groups
from evaluate import joint_packet,patch,task,ProcessPoolExecutor,save
from rig import joint_packet as local
import csv
def test_group(pair):
    n,c=pair
    engine=joint_packet if c=='twig' else local
    step=engine.JointStepper.step
    records={}
    for mode in ('base','four','newlocal','newhistory'):
        rows=[]
        history={'newlocal':'base','newhistory':'four'}.get(mode)
        def wrapper(self,p,g,r):
            if history:
                state=records[history][len(rows)]
                assert state['stamp']==p[0,0]
                self.offset,self.distance=state['offset'],state['distance']
            x=dict(stamp=p[0,0],offset=self.offset,distance=self.distance,drift=self.offset/self.distance)
            y,st=step(self,p,g,r)
            x.update(gain=st[1],count=st[2],angle=st[3],innovation=st[5])
            rows.append(x)
            return y,st
        with patch.object(engine.JointStepper,'step',wrapper):
            task((n,mode,c))
        records[mode]=rows
        save(f'runs/{n}-{c}-{mode}',rows)
    for name in ['newlocal','newhistory']:
        parent='four' if name=='newlocal' else 'base'
        for a,b in zip(records[name],records[parent]):
            assert a['count']==b['count'] and abs(a['innovation']-b['innovation'])<1e-10
    return True
def collect():
    results=[]
    for n,c in groups:
        for m in ['base','four','newlocal','newhistory']:
            r=next(csv.DictReader(open(f'ct/{n}-{c}-{m}.csv')))
            r.pop('seconds',None)
            if m=='base':ref=r.copy()
            assert r['poses']==ref['poses'] and r['paired']==ref['paired']
            r['change']=100*(float(r['ape'])/float(ref['ape'])-1)
            results.append(r)
    save('memory',results)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:list(p.map(test_group,groups))
    collect()
