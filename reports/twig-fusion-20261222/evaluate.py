from holdout import *
from reference import pairs,align,rms
def average(a):return 100*np.expm1(np.mean(np.log(a)))
def getrun(n,m):
    return np.load('runs/'+n+'-'+m+'.npz')
def scaled(x,y):
    # Shape error after separately allowing one scale for diagnostic purposes.
    return np.sum(x*y)/np.sum(x*x)
def shape(x,y):return rms(x*scaled(x,y)-y)
def inspect(n):
    r=getrun(n,'base');t=r['path'][:,0];gt=obs(n)['gt']
    j,i=pairs(t,gt);g=gt[i,1:4];y=g-g.mean(0)
    def fitted(u):return align(u[j,1:4],g)-g.mean(0)
    ref=fitted(r['path']);results=[]
    if n in TEST:ok=np.load('extra/'+n+'.npz')['ok'].mean()
    else:
        z=stored_from(n);ok=z['valid'].mean()if 'valid'in z else np.nan
    for f in sorted(Path('runs').glob(n+'-*.csv')):
        k=f.stem[len(n)+1:]
        if k not in MODES+['common','centered','shuffle43','shuffle44','early20','joint_early20','range_equal','mask_equal']:continue
        v=read(str(f)[:-4])[0];z=getrun(n,k)
        ok_run=np.load('early/'+n+'.npz')['ok'].mean() if 'early' in k else ok
        np.testing.assert_array_equal(t,z['path'][:,0]);x=fitted(z['path'])
        assert len(y)==int(v['paired'])and abs(float(v['ape'])-rms(x-y))<1e-6
        stretch=scaled(ref,x)
        results.append(dict(route=n,model=k,poses=len(t),paired=len(y),init_ok=ok_run,packets=len(z['history']),supported=int((z['history'][:,4]>=10).sum()),ape=rms(x-y),sim3=shape(x,y),stretch=stretch,post_ape=rms(stretch*ref-y),ideal=scaled(x,y),along10=v['along10'],across10=v['across10'],p95=v['p95'],t=v['seconds']))
    return results,ref,y
def main():
    rows=[];controls=[];diag=[];aggregates=[];xy={}
    for n in GT+TEST:
        if not Path('runs/'+n+'-base.csv').exists():continue
        rr,x,y=inspect(n);xy[n]=x,y;rows.extend(rr)
        z=getrun(n,'base')['selected']
        if len(z):
            lens=z[:,3];lens=lens/lens.sum()
            controls.append(dict(route=n,packets=len(z),tracks=int(z[:,2].sum()),increase=np.average(z[:,11],weights=z[:,2]),
                all_log=np.average(z[:,6],weights=z[:,1]),selected_log=np.average(z[:,7],weights=z[:,2]),fixed_gain=np.sum(lens*z[:,5])/np.sum(lens*z[:,4])))
        if Path('runs/'+n+'-joint20.npz').exists():
            a=getrun(n,'joint20')['scales']
            if len(a):
                row=dict(route=n,windows=len(a))
                for i,key in enumerate(['pixel','depth','bias','gyro','gyro_weight'],2):
                    for j in [5,50,95]:row[key+str(j)]=np.percentile(a[:,i],j)
                diag.append(row)
    for n in xy:
        train=[r['stretch']for r in rows if r['route']in GT and r['route']!=n and r['model']=='avg20']
        factor=np.median(train)
        x,y=xy[n]
        r=next(r for r in rows if r['route']==n and r['model']=='base')
        rows.append(dict(r,model='constant',ape=rms(x*factor-y),stretch=factor,post_ape=rms(x*factor-y),ideal=r['ideal']/factor,along10=np.nan,across10=np.nan,p95=np.percentile(np.linalg.norm(x*factor-y,axis=1),95),t=np.nan))
    for r in rows:
        for label in ('base','avg20'):
            old=next((v for v in rows if v['route']==r['route'] and v['model']==label),None)
            r['vs_'+label]=100*(r['ape']/old['ape']-1)if old else np.nan
    for group,ns in [('original',GT),('extra',TEST),('car',cars),('spot',spot),('all',GT+TEST)]:
        for k in sorted(set(r['model']for r in rows)):
            v=[r for r in rows if r['route']in ns and r['model']==k]
            if not v:continue
            base=[r for r in rows if r['route']in [t['route']for t in v]and r['model']=='base']
            assert [r['route']for r in base]==[r['route']for r in v]
            a=col(v,'vs_base');b=col(v,'vs_avg20')
            result=dict(group=group,model=k,N=len(v),better=int((a<-1.e-6).sum()),wins_avg20=int((b<-1.e-6).sum()),vs_avg20=average(1+b/100),median=np.median(a),worst=max(a))
            for key in ('ape','sim3','post_ape','along10','across10','p95'):
                result[key]=average(col(v,key)/col(base,key))
            aggregates.append(result)
    save('metrics',rows);save('aggregate',aggregates);save('mechanism',controls);save('uncertainty',diag)
    for r in aggregates:
        if r['group']in ('original','extra'):print(r['group'],r['model'],r['N'],r['better'],np.round([r[k]for k in ('ape','vs_avg20','sim3','post_ape')],3))
if __name__=='__main__':main()
