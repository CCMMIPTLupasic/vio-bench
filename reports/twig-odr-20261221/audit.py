"""Audit agreement with old APE, heading drift, causal prefixes and reference leakage."""
from confirm import *
from diagnose import reference,net
from reference import align,pairs
def audit(n):
    rows=[r for r in read('repeats') if r['route']==n]
    prev=next(r for r in read('strict_archive') if r['route']==n and r['model']=='auto')
    def array(m,key='ape',cold=False):
        return np.array([float(x[key]) for x in rows if x['model']==m and (float(x['start'])>0)==cold])
    base=array('base')
    np.testing.assert_allclose(base.mean(),float(prev['ape']),atol=1.e-7)
    a,g,t,z=load(n);sensor=dict(np.load('inputs/'+n+'-ref.npz'))
    v=dict(np.load('result/'+n+'-check.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base']
    raw={k:sensor[k] for k in ['native','stamps','acc','pre','gyro']}
    u,trace=poses(raw,inc,Model('gauss',1.))
    np.testing.assert_allclose(np.rad2deg(trace),v['gauss_angle'])
    for j in [21,len(t)//2]:
        lim=2*j+1
        part={k:x[:lim] if k in ['native','pre','gyro'] else x[:x.searchsorted(t[j],side='right')] if k=='stamps' else x[:raw['stamps'].searchsorted(t[j],side='right')] for k,x in raw.items()}
        y,ang=poses(part,inc[:lim-1],Model('gauss',1.))
        np.testing.assert_allclose(y,u[:lim],rtol=0,atol=1.e-9)
        np.testing.assert_allclose(ang,trace[:lim],rtol=0,atol=1.e-9)
    out=[];head=[]
    for m in ['base','double','gauss']:
        h=array(m);z=array(m,cold=True);cold=100*(z/array('base',cold=True)-1)
        assert len(base)==len(h)==8 and len(cold)==3
        out.append(dict(route=n,model=m,ape=h.mean(),min=h.min(),max=h.max(),prev=base.mean(),strict=prev['base'],pct=100*(h.mean()/base.mean()-1),strict_pct=100*(h.mean()/float(prev['base'])-1),wins=sum(h<base),p95=array(m,'p95').mean(),across10=array(m,'across10').mean(),cold_wins=sum(cold<0),cold_worst=cold.max()))
        if n not in ROUTES[:4]:continue
        p=v[m];ts=p[:,0]
        G,pos,up,good=reference(n,ts)
        rr=R.from_quat(p[:,4:]); i,j=np.flatnonzero(good)[[0,-1]]
        rel=G[i]*rr[i].inv()*rr[i:j+1]*G[i:j+1].inv()
        q=rel.as_quat()
        yaw=(np.rad2deg(2*np.arctan2(np.einsum('ij,j->i',q[:,:3],up),q[:,3]))+180)%360-180
        b=next(x for x in read('substitution') if x['route']==n)
        l,h=[np.argmin(abs(ts-float(b[k]))) for k in ('start','end')]
        turn=net(rr[l:h].inv()*rr[l+1:h+1],G[l:h+1],up)
        head.append(dict(route=n,model=m,start=ts[l],end=ts[h],yaw=turn,terminal=yaw[-1],rmse=np.mean(yaw**2)**.5))
        if n=='sand':
            idx,k=pairs(ts,sensor['gt']);gt=sensor['gt'][k,1:4]
            err=np.linalg.norm(align(p[idx,1:4],gt)-gt,axis=1)
            np.savez('result/plot-'+m+'.npz',time=ts[i:j+1],yaw=yaw,t=ts[idx],err=err)
            np.testing.assert_allclose(np.mean(err**2)**.5,array(m)[0],atol=1.e-7)
    print(n,'checked',np.round([q['ape'] for q in out],5),head[-1:] if n=='sand' else '',flush=True)
    return out,head
if __name__=='__main__':
    A,B=zip(*map(audit,ROUTES))
    save('comparison.csv',sum(A,[]));save('heading.csv',sum(B,[]))
    for m in ['base','double','gauss']:
        x=[r for r in sum(A,[]) if r['model']==m]
        print(m,np.mean([r['pct'] for r in x]),np.mean([r['strict_pct'] for r in x]),sum(r['wins'] for r in x),sum(r['cold_wins'] for r in x))
