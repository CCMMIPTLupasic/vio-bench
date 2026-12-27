"""Exploratory analysis of the reference pose used in two-stream step transport."""
from analyze import np,here,Rotation,CASES,measure,write_csv

from tools.track_influence.shared_hook import Integrator

def endpoint(A,B):
    R=Rotation.from_quat(A[:,4:8])*Rotation.from_quat(B[:,4:8]).inv()
    y=A.copy()
    y[1:,1:4]=A[0,1:4]+np.cumsum(R[1:].apply(np.diff(B[:,1:4],axis=0)),axis=0)
    model=Integrator("end")
    actual=np.stack([model.push(a,b) for a,b in zip(A,B)])
    np.testing.assert_allclose(actual,y,rtol=0,atol=2e-10)
    return actual

def run():
 rows=[]
 with np.load(here/'poses.npz') as data:
    for ds in CASES:
        with np.load(here.parents[2]/'vio-window-study-20261212'/(ds+'.npz')) as file:gt,lever=file['gt'],file['lever']
        for k in ['shared','sharedpixel','sharedperm0','sharedperm1']:
            if ds+'_'+k not in data:continue
            A,B,out=(data[ds+'_'+key] for key in (k+'-a',k+'-b',k))
            p=endpoint(A,B)
            old=measure(out,gt,lever)
            new=measure(p,gt,lever)
            rows.append(dict(ds=ds,variant=k,ape_start_m=old['ape_m'],ape_end_m=new['ape_m'],length_start_m=old['mean_2s'],length_end_m=new['mean_2s']))
            print(ds,k,*[round(x,6) for x in list(rows[-1].values())[2:]])
 write_csv(here/'endpoint.csv',rows)
if __name__=='__main__':run()
