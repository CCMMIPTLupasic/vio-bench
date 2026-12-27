from common import *
from collections import defaultdict
def collect(folder='recovery'):
    entries=defaultdict(list)
    for f in sorted((root/folder).glob('*.csv')):
        rows=read(f);r0=next(r for r in rows if r['model']=='y')
        for r in rows:
            key=tuple(r[k] for k in ('case','variant','ds','model'))
            entries[key].append([float(r[k]) for k in ('angle','drift','response','ape')]+[float(r['ape'])/float(r0['ape'])-1.])
    output=[]
    for key,vals in entries.items():
        a=np.array(vals);row=dict(zip(('case','variant','ds','model'),key));row['n']=len(a)
        for k,col in zip(('angle','drift','response','ape','ratio'),a.T):
            for p in (5,50,95):row[k+str(p)]=np.percentile(col,p)
        output.append(row)
    write(folder+'-summary.csv',output)
    return output
if __name__=='__main__':
    s=collect()
    for case in ['pitch','roll','bump','turn','gyro','acc','timing','mixed']:
        print(case)
        for name in ['pre','y','proposed','joint']:
            u=[r for r in s if r['variant']=='main' and r['case']==case and r['model']==name]
            if u:print(name,np.round([r['drift50'] for r in u],3),round(np.mean([r['ratio50'] for r in u])*100,1))
