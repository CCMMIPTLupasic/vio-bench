import csv,sys
import numpy as np
from local import names
def table(path):
    with open(path)as f:return list(csv.DictReader(f))
def summary(dataset,metric='ape',file='results'):
    rows=table(dataset+'/'+file+'.csv')
    methods=list(dict.fromkeys(r['method'] for r in rows))
    print(dataset,metric,' '.join(methods))
    out=[]
    for n in names:
        block=[r for r in rows if r['route']==n]
        if len(block)!=len(methods):continue
        vals=[float(r[metric])for r in block]
        print(n,block[0]['frames'],round(float(block[0]['coverage']),2),*(round(v,5)for v in vals))
        out.append(vals)
    if out:
        v=np.array(out)
        print('wins vs age',(v<v[:,1,None]).sum(0),'median % vs age',np.round(np.median((v/v[:,1,None]-1)*100,axis=0),2))
    return np.array(out)
if __name__=='__main__':
    for dataset in sys.argv[1:] or ['first','second','test']:
        try:summary(dataset)
        except FileNotFoundError:pass
