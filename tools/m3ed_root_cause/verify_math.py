"""Prove pixel-scale invariance and recovery on independent synthetic geometry."""
import json,numpy as np
from run import OUT
from window_proxy import optimize,measurements

def run():
    rng=np.random.default_rng(42);n=80;C=np.c_[np.arange(12)*.05,np.zeros(12),np.arange(12)*.1];R=np.tile(np.eye(3),(12,1,1));K=np.array([[528.727,0,319.5],[0,528.727,199.5],[0,0,1.]])
    q=rng.uniform([100,80],[500,320],(n,2));rays=np.c_[(q-K[:2,2])/np.diag(K)[:2],np.ones(n)];rho=rng.uniform(.08,.15,n);born=np.arange(n)%6;src=[];dst=[];pid=[];obs=[]
    for i in range(n):
        for j in range(born[i]+1,12):
            X=rays[i]/rho[i]+C[born[i]]-C[j];src.append(born[i]);dst.append(j);pid.append(i);obs.append([K[0,0]*X[0]/X[2]+K[0,2],K[1,1]*X[1]/X[2]+K[1,2],1/X[2]])
    d=dict(src=np.array(src),dst=np.array(dst),pid=np.array(pid),R=R,K=K,rays=rays,observed=np.array(obs),source_rho=rho,source_weight=np.full(n,16000.),target_weight=np.full(len(pid),16000.))
    baseline=measurements(C,rho,d)[1];checks={}
    for scale in (.9,1.1):
        r=measurements(C*scale,rho/scale,d)[1];err=float(np.max(np.abs(r[:,:2]-baseline[:,:2])));assert err<1e-8;checks[str(scale)]=err
    est,rr,info=optimize(C*.9,rho/.9,d);error=float(np.max(np.abs(est-C)));assert error<1e-4
    result=dict(scale_gauge_max_pixel_errors=checks,synthetic_metric_recovery_max_position_error_m=error,synthetic_cost_initial=info['cost_initial'],synthetic_cost_final=info['cost_final'],original_CUDA_executed=False)
    (OUT/'math-validation.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))

if __name__=='__main__':run()
