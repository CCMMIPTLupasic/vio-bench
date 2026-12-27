"""Inject known errors only into the comparison channels, not the pose solver."""
from confirm import pnpdata
from angular import *
from tools.native_joint.turn_check import confirmed_gain
from tools.native_joint.turn_gain import TurnGain, _fit

def cases(n):
    a=load(n,'main')
    j,t,g,v=map(np.asarray,zip(*segments(a)))
    z=pnpdata(n)
    truth=np.load(here/(n+'-main-checked.npz'))['h']
    for case in ('clean','gyro','graph','both_visual','offset'):
        for d in ([0] if case=='clean' else [-.005,.005] if case=='offset' else [-.05,-.03,.03,.05]):
            gx=g.copy()
            vx=v.copy()
            u=z[:,1].copy()
            w=z[:,2].copy()
            if case=='gyro':
                gx[:,1]*=1+d
                u*=1+d
            if case=='offset':
                gx[:,1]+=d
                u+=d
            if case in ('graph','both_visual'):
                vx[:,1]*=1+d
            if case=='both_visual':
                w*=1+d
            model=TurnGain(np.eye(3))
            seq=[]
            i=0
            for end,count in a['edges'][24::10]:
                while i<len(j) and j[i]<=end:
                    model.history.append((gx[i,:2],vx[i,:2]-gx[i,:2]))
                    i+=1
                model.update()
                pre=z[:,0]<a['native'][end,0]-a['native'][0,0]-1.e-5
                pre[np.flatnonzero(pre)[:-1024]]=False
                m,sd=_fit(u[pre],w[pre]-u[pre]) if pre.sum()>=10 else (0.,1.)
                seq.append([model.gain,confirmed_gain(model.gain,m,sd)])
            seq=np.array(seq)
            if case=='clean':
                np.testing.assert_allclose(seq[:,1],truth[:,-1],atol=1.e-6)
            for k,tag in enumerate(['turn','checked']):
                vals=seq[:,k]
                active=vals[vals!=0]
                yield dict(ds=n,case=case,delta=d,method=tag,updates=len(vals),active=len(active),mean=np.mean(active) if len(active) else 0.,last=vals[-1],correct_sign=bool(len(active) and d*np.mean(active)<0) if case=='gyro' else '')
if __name__=='__main__':
    rows=[r for n in routes for r in cases(n)]
    save('stress.csv',rows)
    for d in [.03,.05,.005]:
        for case in ['graph','gyro','both_visual','offset']:
            for method in ['turn','checked']:
                part=[r for r in rows if r['case']==case and r['ds']!='rosario' and r['method']==method and abs(r['delta'])==d]
                if not part:continue
                print(d,case,method,sum(r['active']>0 for r in part),sum(r['active'] for r in part),sum(r['updates'] for r in part),[r['ds']+('+' if r['delta']>0 else '-') for r in part if r['active']>0])
