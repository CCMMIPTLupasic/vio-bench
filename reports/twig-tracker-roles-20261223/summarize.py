import numpy as np,csv
from stats import save
def read(n):
    return list(csv.DictReader(open(n+'.csv')))
def val(a,m,k='ape'):
    return np.median([float(x[k]) for x in a if x['mode']==m])
def summarize():
    rows=read('horizon')
    assert len(rows)==234
    out=[]
    for pool,tr in [('common','ct3'),('common','klt'),('ct3_visible','ct3')]:
        for n in dict.fromkeys(r['route'] for r in rows):
            a=[r for r in rows if (r['route'],r['pool'],r['tracker'])==(n,pool,tr)]
            assert len(a)==13 and len(set(r['poses'] for r in a))==1
            assert len(set(r['N']for r in a if r['mode'] in ['max2','equal9']))==1
            out.append(dict(pool=pool,tracker=tr,route=n,poses=a[0]['poses'],**{k+'_'+m:val(a,m,k) for k in ['ape','sim3','scale','rpe','N','long_share']for m in ['max2','max4','max9','equal9']}))
            print(pool,tr,n,a[0]['poses'],*[round(float(x),3) for x in list(out[-1].values())[4:12]])
    print('max step',max(float(r['step']) for r in rows))
    save('summary',out)
if __name__=='__main__':summarize()
