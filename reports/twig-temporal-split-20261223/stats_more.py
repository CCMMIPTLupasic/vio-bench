from batch import splits
from common import names,save
import csv,numpy as np
def read(n):
    with open(n+'.csv')as f:return list(csv.DictReader(f))
def summary(show=True):
    rows=[]
    for typ,cond,cols in [('depth',{'age':'0'},['Zmed','mae','Z20']),('pred',{'reference':'slerp'},['median','mae','bad','cost']),('pred',{'reference':'bridge'},['median','mae','bad','cost'])]:
        raw=read('first/'+typ)
        for group in ('car','spot','all'):
            vals=[r for r in raw if all(r[x]==y for x,y in cond.items()) and (group=='all' or (group=='spot')==r['route'].startswith('spot'))]
            for m in dict.fromkeys(r['method'] for r in vals):
                sub=[r for r in vals if r['method']==m]
                row=dict(group=group,subset=next(iter(cond.values())),method=m,N=sum(int(r['N'])for r in sub))
                for k in cols:row[k]=np.mean([float(r[k])for r in sub])
                rows.append(row)
                if show:print(group,row['subset'],m,row['N'],np.round([row[x]for x in cols],4))
    return rows
if __name__=='__main__':summary()
