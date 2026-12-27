from batch import splits
from common import names,save
import csv,numpy as np
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def summary():
    rows=[];stats=[]
    for s in splits:
        records=read(s+'/out')+read(s+'/shifts')
        for n in names:
            r={x['method']:x for x in records if x['route']==n}
            assert len(r)==6 and len(set(v['frames'] for v in r.values()))==1
            base=dict(route=n,split=s,frames=int(r['base']['frames']),platform='spot' if n.startswith('spot') else 'car')
            vals={k:float(v['ape']) for k,v in r.items()}
            for b,m in [('base','relative'),('geo','full'),('base','full'),('base','partial'),('base','conditional'),('partial','conditional')]:
                k=m+'_vs_'+b
                base[k]=100*(1-vals[m]/vals[b])
                base['rpe_'+k]=100*(1-float(r[m]['rpe'])/float(r[b]['rpe']))
            rows.append(dict(**base,**vals))
    save('ape',rows)
    for group in ('all','held','held_full','car','spot',*names):
        sel=[r for r in rows if group in ('all',r['platform'],r['route']) or (group in ('held','held_full') and r['split']!='first' and (group!='held_full' or r['frames']==84))]
        for k in ('relative_vs_base','full_vs_geo','full_vs_base','partial_vs_base','conditional_vs_base','conditional_vs_partial'):
            a=np.array([r[k] for r in sel])
            stats.append(dict(group=group,comparison=k,N=len(a),wins=sum(a>0),median=np.median(a),worst=a.min(),best=a.max(),median_rpe=np.median([r['rpe_'+k] for r in sel])))
            print(group,k,len(a),sum(a>0),np.round([np.median(a),a.min(),a.max(),stats[-1]['median_rpe']],3))
    save('changes',stats)
if __name__=='__main__':summary()
