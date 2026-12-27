"""Aggregate paired counterfactuals without treating overlapping trials as new routes."""
import csv,json,sys
from pathlib import Path
import numpy as np
from collections import defaultdict
def save(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def aggregate(panel,partial=False):
    data=[]
    for fn in sorted(Path(panel).glob('*.json')):
        r=json.loads(fn.read_text())
        if panel=='confirm':
            base,soft,main,guard=r
            assert len(r)==4 and base['method']=='base' and main['method']=='soft20'
            for i in r[1:]:
                i['vs_rival']=100*(i['ape']/soft['ape']-1)
                i['vs_optical']=100*(i['ape']/guard['ape']-1)
                i['base']=base['ape']
            data.extend(r[1:])
        else:
            assert len(r)==2
            for i in r:
                i['vs_rival']=100*(i['ape']/r[0]['ape']-1)
                i['vs_optical']=0.
                i['base']=i['ape']/(1+i['pct']/100.)
            data.extend(r)
    if not partial:
        assert len(data)==dict(confirm=1536*3,diversity=1680*2)[panel]
        save(f'{panel}-results.csv',data)
    groups=defaultdict(list)
    for i in data:
        for route in [i['route'],'ALL']:
            for kind in [i['kind'],'ALL']:groups[route,kind,i['method']].append(i)
    summary=[]
    for (n,k,method),rows in sorted(groups.items()):
        x=np.array([i['pct'] for i in rows])
        z=np.array([i['vs_rival'] for i in rows])
        opt=np.array([i['vs_optical'] for i in rows])
        v=np.percentile(x,[5,50,95,100]);assert np.isfinite(v).all()
        entry=dict(route=n,kind=k,method=method,total=len(rows),win5=int((x< -5).sum()),loss5=int((x>5).sum()),win=int((x< -1.e-6).sum()),loss=int((x>1.e-6).sum()),p05=v[0],median=v[1],p95=v[2],worst=v[3],delta_m=np.mean([i['ape']-i['base'] for i in rows]),vs_med=np.median(z),vs_p95=np.percentile(z,95),vs_loss5=int((z>5).sum()),vs_win5=int((z< -5).sum()),vs_max=z.max(),optical=np.median(opt),opt_win5=int((opt< -5).sum()),opt_loss5=int((opt>5).sum()))
        summary.append(entry)
        if method==dict(confirm='soft20',diversity='retain0.05')[panel] and (n=='ALL' or k=='ALL'):
            print(n,k,*[round(float(entry[u]),2) for u in 'total win5 loss5 median p95 worst vs_med vs_win5 vs_loss5 vs_max'.split()])
    if not partial:save(f'{panel}-summary.csv',summary)
def klt():
    sd=[]
    for fn in sorted(Path('klt').glob('*.csv')):
        t=list(csv.DictReader(fn.open()))
        assert len(t)==4 and len(set(i['paired'] for i in t))==1
        for row in t:
            row['delta_pct']=100*(float(row['ape'])/float(t[1]['ape'])-1)
            sd.append(row)
    assert len(sd)==240
    save('klt-control.csv',sd)
    stats=[list(csv.DictReader(fn.open()))[0] for fn in sorted(Path('klt').glob('*.stats'))]
    assert len(stats)==60
    save('klt-check.csv',stats)
    for n in ('sand','ponds','city','long','penno','ALL'):
        sel=[r for r in sd if r['method']=='guard' and (n=='ALL' or r['route']==n) and r['scenario']!='clean']
        print(n,len(sel),sum(x['delta_pct']<0 for x in sel),np.round(np.percentile([x['delta_pct'] for x in sel],[0,50,100]),2))
if __name__=='__main__':
    for x in ('confirm','diversity'):
        print(x);aggregate(x,'--partial' in sys.argv)
    if '--partial' not in sys.argv:klt()
