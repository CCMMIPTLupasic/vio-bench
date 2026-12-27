from base import *
def matched(n,path):
    name=Path('refs/'+n+'.npz')
    if not name.exists():
        import sys
        sys.path.append(os.environ.get('PREV','../twig-residuals-20261222'))
        from inputs import obs
        from reference import pairs
        gt=obs(n)['gt']
        j,i=pairs(path[:,0],gt)
        name.parent.mkdir(exist_ok=True)
        np.savez_compressed(name,idx=j,xyz=gt[i,1:4],t=path[j,0])
    r=np.load(name)
    np.testing.assert_array_equal(path[r['idx'],0],r['t'])
    return r['idx'],r['xyz']
def centered(x):return x-x.mean(0)
def align(x,y):
    a=centered(x)
    u,_,v=np.linalg.svd(np.einsum('ij,ik->jk',a,centered(y)))
    u[:,-1]*=np.sign(np.linalg.det(u@v))
    return np.einsum('ij,jk->ik',a,u@v)
def rmse(e):return np.sqrt(np.mean(np.sum(e**2,axis=1)))
def gain(x,y):return np.sum(x*y)/np.sum(x*x)
def main():
    out=[];summary=[]
    for n in cars+spot:
        if not Path('matched/'+n+'.npz').exists():continue
        for mode in ('base','avg5','patch','both','spread','avg2','avg10','avg20'):
            d='sweep/' if mode in ('avg2','avg10','avg20')else 'matched/'
            if not Path(d+n+'.npz').exists():continue
            v=np.load(d+n+'.npz')[mode];idx,gt=matched(n,v)
            y=centered(gt);x=align(v[idx,1:4],y)
            r=next(k for k in read(d+n) if k['model']==mode)
            ape=rmse(x-y);assert abs(ape-float(r['ape']))<1e-6
            if mode=='base':ref=x;err=ape
            factor=gain(ref,x);best=gain(x,y)
            out.append(dict(route=n,model=mode,N=len(idx),ape=ape,pct=100*(ape/err-1),stretch=factor,scale_only=rmse(ref*factor-y),
                ideal_gain=best,sim3=rmse(best*x-y),along10=r['along10'],across10=r['across10']))
    for r in out:
        n=r['route'];v=np.load('matched/'+n+'.npz')['base'];idx,gt=matched(n,v)
        x=align(v[idx,1:4],gt);y=centered(gt)
        ext=[q['stretch'] for q in out if q['model']==r['model'] and q['route']!=n]
        r['shared_gain']=np.median(ext) if ext else 1.
        r['shared_ape']=rmse(x*r['shared_gain']-y)
    save('effects',out)
    for mode in ('avg2','avg5','avg10','avg20','patch','both','spread'):
        for group,nn in [('all',cars+spot),('car',cars),('spot',spot)]:
            v=[r for r in out if r['model']==mode and r['route']in nn]
            if not v:continue
            b=[r for r in out if r['model']=='base' and r['route'] in [g['route']for g in v]]
            def effect(k,j):return 100*np.expm1(np.mean(np.log(col(v,k)/col(b,j))))
            summary.append(dict(group=group,model=mode,N=len(v),better=sum(col(v,'pct')<0),ape=effect('ape','ape'),median=np.median(col(v,'pct')),worst=max(col(v,'pct')),scale_only=effect('scale_only','ape'),shared=effect('shared_ape','ape'),sim3=effect('sim3','sim3'),along10=effect('along10','along10'),across10=effect('across10','across10')))
    save('summary',summary)
if __name__=='__main__':main()
