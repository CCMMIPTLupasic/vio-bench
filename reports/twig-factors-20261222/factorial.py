"""Path-specific 2^3 intervention. A bit switches on synchronization at that computational stage."""
from fresh_run import *
from clock_model import retime
from rig.gyro_tilt import GyroTilt
from rig.velocity_window import VelocityWindow
from itertools import permutations
def altered(a,n):
    t=a['t'];s=a['stamps'];w=a['rates'];f=a['acc']
    tau=np.load('clocks/'+n+'.npz')['pnp'][:,0]
    ts,r,acc=retime(t,s,w,f,tau)
    return dict(a,stamps=ts,rates=r,acc=acc)
def recompute(n,a,init,frames):
    obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    state=streaming.PoseStream(a['T'],a['K'],a['stamps'],a['rates'],a['acc'],tuning=TUNING)
    pre=[];gyro=[];cov=[];scale=[]
    def capture(row,g,valid,gain=1.,**kw):
        pre.append(row.copy());gyro.append(np.r_[g,float(valid)])
        if len(pre)>1 and len(pre)%2==1:
            Q=state.joint.covariance
            cov.append(Q.copy()if Q is not None else np.full((10,10),np.nan))
            scale.append(gain)
        return []
    state._window_row=capture
    for i,x in enumerate(init):
        state.push(x,x,frames(i),lambda:obs[(i-2)//2])
    return dict(pre=np.array(pre),gyro=np.array(gyro),gain=np.array(scale),cov=np.stack(cov))
def replay_angle(a,h):
    window=VelocityWindow(a['stamps'],a['acc'],observer=TUNING.tilt_observer)
    tilt=GyroTilt(speed_mps=TUNING.tilt_speed_mps)
    out=[]
    for i,(p,q)in enumerate(zip(h['pre'],h['gyro'])):
        valid=bool(q[4])
        row=tilt.advance(p,q[:4],valid,window.impulse)
        j=(i-1)//2
        C=h['cov'][j] if i>0 else None
        if C is not None and np.isnan(C).all():C=None
        out.extend(window.advance(row,q[:4],valid,h['gain'][j] if i else 1.,C))
    return np.array(out)
def one(n):
    a=data(n);b=altered(a,n);a.update(lever=np.zeros(3),live=a['pre'])
    s0=dict(np.load(f'rebuild/{n}-base.npz'));s1=dict(np.load(f'sensitivity/{n}-online.npz'))
    d0,d1=s0['init'],s1['init']
    rows=[];paths={}
    for c in (0,1,2,3):
        h=s0 if c==0 else s1 if c==3 else recompute(n,b if c&2 else a,d1 if c&1 else d0,lambda i:camera(n,i))
        for k in (0,4):
            path=replay_angle(b if k else a,h)
            code=c+k
            if code in [0,7]:np.testing.assert_allclose(path,(s1 if code else s0)['base'],atol=1.e-7)
            m=score(a,path);nc,ape=independent(a,path)
            assert m['paired']==nc and abs(m['ape']-ape)<1e-6
            rows.append(dict(route=n,code=code,init=code&1,gyro=(code>>1)&1,force=(code>>2)&1,**m))
            paths['v'+str(code)]=path
    val={r['code']:r['ape']for r in rows}
    contribution=np.zeros(3)
    for perm in permutations(range(3)):
        flag=0
        for bit in perm:
            new=flag+2**bit
            contribution[bit]+=(val[new]-val[flag])/6
            flag=new
    np.testing.assert_allclose(contribution.sum(),val[7]-val[0])
    out=dict(route=n,base=val[0],final=val[7],delta=val[7]-val[0],init=contribution[0],gyro=contribution[1],acc=contribution[2])
    print(n,np.round(list(out.values())[1:],5),flush=True)
    save('effects/'+n+'.csv',rows)
    np.savez_compressed('effects/'+n+'.npz',**paths)
    return rows,out
if __name__=='__main__':
    Path('effects').mkdir(exist_ok=True)
    res=list(map(one,SPOT+FOUR));save('factorial.csv',sum([x[0]for x in res],[]));save('contributions.csv',[x[1] for x in res])
