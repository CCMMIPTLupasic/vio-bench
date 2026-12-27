from batch import splits
from local import names
from stats import np,save
from pathlib import Path
import csv
def rows(p):
    with open(p)as stream:return list(csv.DictReader(stream))
def summarize():
    table=[]
    for split in splits:
        records=rows(split+'/shared.csv')+rows(split+'/motion.csv')
        for n in names:
            r={x['method']:x for x in records if x['route']==n}
            frames=int(r['shared']['frames'])
            assert all(int(x['frames'])==frames for x in r.values())
            a=dict(split=split,route=n,platform='spot' if n.startswith('spot')else 'car',poses=frames)
            for tag in ('shared','walk','shared_shift','walk_shift'):
                a[tag]=float(r[tag]['ape'])
                a['rpe_'+tag]=float(r[tag]['rpe'])
                assert float(r[tag]['step'])<1e-5,(split,n,tag,r[tag]['step'])
            table.append(a)
    save('ape',table)
    out=[]
    for platform in ('car','spot','all'):
        for group in ('all','held','full','held_full'):
            part=[r for r in table if (platform=='all' or platform==r['platform'])and ('held' not in group or r['split']!='first')and('full'not in group or r['poses']==84)]
            for base,new in [('shared','walk'),('shared_shift','walk_shift'),('shared','shared_shift'),('walk','walk_shift')]:
                gain=100*np.array([1-r[new]/r[base] for r in part])
                out.append(dict(platform=platform,group=group,base=base,new=new,N=len(gain),wins=sum(gain>0),median=np.median(gain),worst=min(gain),best=max(gain)))
    save('changes',out)
if __name__=='__main__':summarize()
