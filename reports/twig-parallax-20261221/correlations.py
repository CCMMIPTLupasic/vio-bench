from predict import *
from state import read_obs
def truth(n):
    o=read_obs(n)
    G,_,up,valid=reference(n,o['t'])
    raw=np.load('result/'+n+'-epi.npz')['gyro']
    delta=(G[:-1].inv()*G[1:])*R.from_rotvec(np.nan_to_num(raw)).inv()
    gt=(delta.as_rotvec()*o['axis']).sum(axis=1)/o['dt']
    ok=np.isfinite(o['omega'])&valid[:-1]&valid[1:]&np.isfinite(gt)
    return o,np.where(ok,gt,np.nan)
def acf(x,lag):
    a=x[:-lag];b=x[lag:];ok=np.isfinite(a+b)
    return np.corrcoef(a[ok],b[ok])[0,1] if ok.sum()>1 else np.nan
def main():
    rows=[]
    for n in ROUTES[:4]:
        o,gt=truth(n)
        for tag,z in [('gyro',-gt),('old',o['old']-gt),('graph',o['graph']-gt),('klt',o['klt']-gt),('gap',o['graph']-o['klt'])]:
            e=np.rad2deg(z);s=np.nanstd(e);m=np.nanmean(e)
            r=dict(route=n,signal=tag,std=s,avg=m,**{'lag'+str(j):acf(e,j) for j in [1,2,3,5,10,20]})
            rows.append(r);print(n,tag,np.round(list(r.values())[2:],3))
    save('correlations.csv',rows)
if __name__=='__main__':main()
