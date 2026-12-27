from trials import *
def avg(d):return np.expm1(np.mean(np.log(d)))*100
def values(mode,frac,inj=0.,key='ape',routes=ns):
    return np.array([float(read(filename(n,mode,frac,inj))[0][key])for n in routes])
def describe(mode,f,inj=0.,routes=ns):
    base=values('base',f,inj,routes=routes)
    old=values('old',f,inj,routes=routes)
    a=values(mode,f,inj,routes=routes)
    r=a/base
    sh=values(mode,f,inj,'shape',routes)/values('base',f,inj,'shape',routes)
    return dict(model=mode,start=f,inj=inj,N=len(a),geo=avg(r),median=np.median(r-1)*100,worst=(r.max()-1)*100,route=routes[r.argmax()],better=(r<1-1.e-6).sum(),worse=(r>1+1.e-6).sum(),flat=(np.abs(r-1)<=1.e-6).sum(),shape=avg(sh),vs_old=avg(a/old),beats_old=(a<old-1.e-6).sum())
if __name__=='__main__':
    ss=[]
    for mode in sorted(set(f.stem.split('-')[1] for f in Path('runs').glob('m3ed-*-0-0.csv'))):
        for f in [0,.5]:
            try:
                r=describe(mode,f)
                print(mode,f,*(round(r[k],2)for k in ['geo','worst','better','worse','vs_old','beats_old']),r['route'])
                ss.append(r)
            except FileNotFoundError:pass
    save('comparison',ss)
