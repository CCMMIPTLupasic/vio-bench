from correlations import *
from info_model import solve,MODES
from summary import read
def details():
    rows=[];phase=[];window=[]
    for n in ROUTES:
        o=read_obs(n)
        if n in ROUTES[:4]:
            _,gt=truth(n)
            for key in ('graph','klt','old','pre'):
                e=np.rad2deg(o[key]-gt);ok=np.isfinite(e.reshape(-1,2)).all(1)
                v=e.reshape(-1,2)[ok]
                phase.append(dict(route=n,source=key,n=len(v),first=v[:,0].mean(),second=v[:,1].mean(),single=np.mean(v**2)**.5,paired=np.mean(v.mean(axis=1)**2)**.5))
        for mode in MODES:
            x=solve(o,mode)
            rows.append(dict(route=n,model=mode,bias=np.rad2deg(x[-1,0]),pct=x[-1,1]*100,phase_dps=np.rad2deg(x[-1,2]),sd_pct=np.sqrt(x[-1,3])*100))
        for dur in [1.,2.,5.,10.,20.,1.e4]:
            x=solve(o,'schur',window=dur)
            window.append(dict(route=n,seconds=dur,pct=x[-1,1]*100,sd_pct=np.sqrt(x[-1,3])*100))
    save('parameters.csv',rows);save('phase.csv',phase);save('windows.csv',window)
if __name__=='__main__':details()
