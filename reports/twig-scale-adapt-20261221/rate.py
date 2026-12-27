from filters import *
rates=[.005,.0075,.010,.015,.020]
def sweep(n):
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);out=[]
    size=len(d['t']);j=size//2;clock=d['edges'][1:]-d['edges'][j]
    zz=[]
    for after in (-1,1):
        sign=np.full(size,after);sign[:j]=-after
        zz.append(motion(d['t'],d['v']*(1-.10*sign[:,None]),d['f']))
    for kind in ('beta','constant'):
        for q in rates:
            def filter_z(z):
                return kalman(z,d['h'],px=kind=='beta',q=q,k=0)
            b=filter_z(d['z'])
            name=kind+'_'+str(q)
            r=score(n,d,a,name,b,depth(d))
            for z,label,sign in zip(zz,['longer','shorter'],[-1,1]):
                series=filter_z(z)[j:]*sign
                for threshold,suffix in [(0.,''),(.005,'_strong')]:
                    k=np.flatnonzero(np.convolve((series>threshold).astype(int),np.ones(3),mode='valid')>=3)
                    r[label+suffix]=clock[j+k[0]+2] if len(k) else ''
            out.append(dict(q=q,kind=kind,**r))
    save(str(dst/f'rates-{n}.csv'),out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(sweep,cams)),[])
    save('rates.csv',out)
