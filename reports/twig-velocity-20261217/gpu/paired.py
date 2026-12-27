"""Combine complete paired scenarios. Keep machine and variant columns."""
from pathlib import Path
import numpy as np
import csv,sys,zipfile,io,itertools
root=Path(__file__).parent
def read(p):
 with open(p) as f:return list(csv.DictReader(f))
def write(path,rows):
 with open(path,'w') as f:w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def analyze(day,remote):
 z=zipfile.ZipFile(remote)
 assert z.testzip() is None
 def combined(name):
    seen=set()
    for path in sorted((day/name).glob('*.csv')):
        seen.add(path.name)
        yield path.name,'macOS',read(path)
    for path in sorted(z.namelist()):
        if path.startswith(name+'/') and path.endswith('.csv'):
            assert Path(path).name not in seen
            yield Path(path).name,'Linux',list(csv.DictReader(io.TextIOWrapper(z.open(path))))
 for name in ['observer','observer-start']:
    out=[]
    for file,machine,q in combined(name):
        x=q[0];vals={a['model']:float(a['ape']) for a in q}
        old=vals['current'];v=vals['locked'];o=vals['middle-mild']
        assert old>0 and v>0 and o>0
        out.append(dict(case=x['case'],variant=x['variant'],ds=x['ds'],rep=x['rep'],machine=machine,turn=old,velocity=v,observer=o,vgain=100*(1-v/old),ogain=100*(1-o/old),change=100*(1-o/v)))
    if not out:continue
    print(name,len(out))
    def report(g):
        return [(f,round(np.mean([r[f] for r in g]),3),sum(r[f]>0 for r in g)) for f in ('vgain','ogain','change')]
    print(report(out))
    for k in sorted(set(r['ds'] for r in out)):print(k,report([r for r in out if r['ds']==k]))
    write(root/(name+'-pairs.csv'),out)
 for name in ['coherent','shift','linkwhole']:
    out=[]
    for file,machine,q in combined(name):
        for x in q:out.append(dict(machine=machine,**x))
    if not out:continue
    print(name,len(out))
    write(root/(name+'-events.csv'),out)
    for k in sorted({(x['case'],x['seconds'],x['model']) for x in out}):
        if k[2] not in ('observer','graph','packet','continuity'):continue
        g=[x for x in out if (x['case'],x['seconds'],x['model'])==k and np.isfinite(float(x['sensitivity']))]
        print(k,len(g),round(float(np.median([abs(float(x['sensitivity'])) for x in g])),4),round(float(np.nanmedian([float(x['noise_ratio']) for x in g])),4))
 pairs=[]
 for name,machine,q in combined('pairlink'):
    v={x['model']:float(x['ape']) for x in q}
    x=q[0]
    pairs.append(dict(case=x['case'],variant=x['variant'],ds=x['ds'],rep=x['rep'],machine=machine,**v,change=100*(1-v['continuity']/v['observer']),gain=100*(1-v['continuity']/v['turn'])))
 if pairs:
    write(root/'link-pairs.csv',pairs)
    print('continuity',len(pairs),np.mean([x['change'] for x in pairs]),np.mean([x['gain'] for x in pairs]),sum(x['change']>0 for x in pairs))
 for label in ('contrast','force','support','checkdv'):
    allrows=[]
    for f in sorted(z.namelist()):
        if f.startswith(label+'-') and f.endswith('.csv'):allrows.extend(csv.DictReader(io.TextIOWrapper(z.open(f))))
    if allrows:write(root/(label+'.csv'),allrows)
if __name__=='__main__':analyze(Path(sys.argv[1]),sys.argv[2])
