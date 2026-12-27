from contrast import *
def read_csv(f):
    with open(f) as stream:return list(csv.DictReader(stream))
clean=read_csv('results.csv')+read_csv('contrast.csv')
tags=list(configs)+list(tests)
perturb=['observer','slow03','smooth3','smooth6wide']
def check(rows,stress):
    for r in rows:
        n,tag=r['route'],r['tag']
        f=('stress/'+n+'-'+tag+str(int(float(r['input_pct']))) if stress else 'runs/'+n+'-'+tag)+'.npz'
        with np.load(f) as z:p=z['p']
        a=load(n)
        assert np.isfinite(p).all()
        np.testing.assert_array_equal(a['live'][:,0],p[:,0])
        if not stress and tag=='observer':e.validate(p,a['live'])
        m,u=independent(a,p)
        assert m==int(r['paired']) and abs(u-float(r['ape']))<1e-8
def packets():
    prior=read_csv('../twig-imu-20261220/packets.csv')
    rows=[]
    for n in e.routes:
        samples=[r for r in prior if r['route']==n]
        if not samples:continue
        origin=load(n)['pre'][0,0]
        times=np.array([origin+float(r['sec'])+.5*float(r['dt']) for r in samples])
        error=np.array([100*float(r['error_fraction']) for r in samples])
        for tag in tags[1:]:
            t=np.load('runs/'+n+'-'+tag+'.npz')['trace']
            idx=np.searchsorted(t[:,1],times-1e-6).clip(0,len(t)-1)
            ok=abs(t[idx,1]-times)<1e-6
            b=100*t[idx[ok],4]
            rows.append(dict(route=n,tag=tag,all_packets=len(samples),matched=len(b),signed_error_pct=np.median(error[ok]),median_b_pct=np.median(b),median_step_change_pp=100*np.median(np.clip(t[idx[ok],9],-.1,.1)-np.clip(t[idx[ok],8],-.1,.1))))
    save('packet_bias.csv',rows)
if __name__=='__main__':
    packets()
    stress=read_csv('injected.csv')
    assert len(clean)==len(stress)==96
    assert {(r['route'],r['tag']) for r in clean}=={(n,k) for k in tags for n in e.routes}
    assert {(r['route'],r['tag'],float(r['input_pct'])) for r in stress}=={(n,k,f) for k in perturb for n in e.routes for f in [-5.,5.]}
    rows=[]
    for tag in tags:
        sel=[r for r in clean if r['tag']==tag]
        a=np.array([float(r['pct_ape']) for r in sel])
        resp=[np.mean([float(r['response_pct']) for r in stress if r['route']==n and r['tag']==tag]) for n in e.routes] if tag in perturb else []
        rows.append(dict(tag=tag,better=int((a<0).sum()),median_pct=np.median(a),worst_pct=max(a),best_pct=min(a),median_along10_pct=np.median([float(r['pct_along10']) for r in sel]),response_pct=np.median(resp) if resp else ''))
    for data,mode in [(clean,False),(stress,True)]:check(data,mode)
    save('summary.csv',rows)
    print('verified',len(clean)+len(stress))
