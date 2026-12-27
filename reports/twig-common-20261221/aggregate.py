from summary import *
def array(rows,method,k='pct'):
    return np.array([[float(r[k]) for r in rows if r['route']==n and r['model']==method] for n in ROUTES])
def aggregate():
    d=matrix();seed=read('seeds')
    records=[]
    for i,n in enumerate(ROUTES):
        for m in ['unshrunk','pixel','bound']:
            means={k:array(seed,m,k)[i].mean() for k in ('ape','p95','pct','bias10','rmse10')}
            p=array(seed,m)[i]
            ref=d[n,'strict']
            records.append(dict(route=n,model=m,base=ref['ape'],base95=ref['p95'],basebias=ref['bias10'],**means,
                wins=int(sum(p<0)),minimum=p.min(),maximum=p.max()))
    save('comparison.csv',records)
if __name__=='__main__':
    aggregate()
    for m in ['unshrunk','pixel','bound']:
        x=array(read('seeds'),m);print(m,x.mean(),x.mean(0),x.min(0),x.max(0),sum((x<0).ravel()))
    for m in ['joint','pixel_joint']:
        x=array(read('restart'),m)[:,1:];print(m,(x<0).sum(),x.max())
