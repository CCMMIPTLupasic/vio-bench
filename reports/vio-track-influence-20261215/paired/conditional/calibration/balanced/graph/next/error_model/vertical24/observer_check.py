from gate_es import *
from tools.native_joint.velocity_window import VelocityWindow
def check(a):
    w=VelocityWindow(a['stamps'],a['acc'],observer=True)
    z=prep(a);f=gate_inputs(a,z)
    d0=parameters('half').delta(z)
    d,b=predict_es(a,z,replace(round_es,span=6.5))
    u=weights(z,'mild',d-d0,f,b)
    change=d0+u[:,None]*(d-d0)
    y=rotate(a['post'],change);target=complete(a,y)
    result=[]
    for j,(p,g) in enumerate(zip(a['post'],a['gyro'])):
        i=max(0,(j-1)//2)
        C=a['cov'][i]
        result.extend(w.advance(p,g[:4],g[4]>0,a['log'][i,1],C if np.isfinite(C).all() else None))
        st=w.gravity.observer
        if abs(st.weight-u[j])>1.e-7 or np.max(abs(st.x-b[j]))>1.e-7 or np.max(abs(change[j]-w.gravity.delta))>1.e-7:
            raise ValueError((a['ds'],j,st.weight,u[j],st.x,b[j],change[j],w.gravity.delta))
    r=np.array(result)
    print(a['ds'],a['variant'],np.max(abs(target-r)),flush=True)
    np.testing.assert_allclose(r,target,atol=1.e-8,rtol=0.)
    np.savez_compressed(root/'frozen'/f"{a['ds']}-{a['variant']}-observer.npz",y=target,p=publish(a,target))
if __name__=='__main__':
    for v in ['main','wide']:
        for n in routes:check(load(n,v))
