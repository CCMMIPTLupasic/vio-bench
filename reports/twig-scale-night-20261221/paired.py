import numpy as np,csv,json
from pathlib import Path
from collections import defaultdict
def write(name,rows):
    with open(name,'w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
def analyze(files):
    d=defaultdict(list);raw=[];summary=[]
    for f in files:
        with np.load(f) as z:rows=json.loads(str(z['results']))
        raw.extend(rows)
        if rows[0]['rep']==0:continue
        for r in rows[1:]:
            for n in ('overall',r['route']):
                d[n,r['block'],r['method']].append(r)
    for (n,b,tag),g in sorted(d.items()):
        x=np.array([r['pct'] for r in g]);v=np.array([r['ape'] for r in g]);u=v/(1+x/100)
        summary.append(dict(route=n,block=b,tag=tag,N=len(x),median_pct=np.median(x),mean_pct=np.mean(x),p90_pct=np.percentile(x,90),p05_pct=np.percentile(x,5),worst_pct=np.max(x),mean_base=u.mean(),mean_test=v.mean(),better=int((x<0).sum()),worse5=int((x>5).sum())))
        if n=='overall' or tag=='dual':
            print('%-7s %-8s %-7s %3d %+6.2f %% p90 %+6.2f %% worse5 %s'%(n,b,tag,len(x),np.median(x),np.percentile(x,90),(x>5).sum()))
    write('perturb.csv',raw);write('paired.csv',summary)
if __name__=='__main__':analyze(sorted(Path('perturb').glob('*.npz')))
