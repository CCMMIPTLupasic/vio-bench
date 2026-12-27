"""Sensitivity to regularization and the convention for v times angular speed."""
from estimate import *
from replay import change
from score import score
def run():
    rows=[];times=[]
    for n in routes:
        label=n+'-main'
        data=dict(np.load(label+'-data.npz'))
        orig=np.load(folder.parent/(label+'-checked.npz'))
        h=orig['h']
        for tag,sc,walk,debias in [('default',.01,1.e-5,False),('tight',.003,1.e-5,False),('loose',.03,1.e-5,False),('fixed_b',.01,0.,False),('fast_b',.01,1.e-4,False),('debias',.01,1.e-5,True)]:
            plan=[];previous=0.;which=[]
            for t,_,_,_,_,_,gain in h:
                estimates=[]
                for name in ['graph','pnp']:
                    z=mask(data[name],t,name)
                    if debias:
                        z=z.copy()
                        z[:,3]=(z[:,2]+estimate(z,'kd',walk)[0][0])*z[:,6]
                    estimates.append(estimate(z,'kcd',walk,np.array([.03,sc,.010])))
                (u,s),(v,r)=estimates
                enough=u[2]*v[2]>0 and abs(u[2])>=3*s[1] and abs(v[2])>=3*r[1] and abs(u[2]-v[2])<3*np.hypot(s[1],r[1])
                active=enough and previous*u[2]>0
                previous=u[2] if enough else 0.
                if active:which.append(t)
                plan.append(.5*(u+v) if active else [0,gain,0,0])
            times.append(dict(ds=n,variant=tag,updates=len(which),times=' '.join('%.3f'%v for v in which)))
            if which or n=='winter':
                a=load(n,'main')
                p,y,_=change(a,h,np.asarray(plan),'switch')
                q,_=score(n,a,p,y)
                if tag=='default':
                    np.testing.assert_allclose(p,np.load(label+'-guard.npz')['p'],rtol=0.,atol=2.e-7)
                print(n,tag,np.round(which,2),round(q['ape'],6),round(q['end'],5),flush=True)
                rows.append(dict(ds=n,variant=tag,updates=len(which),**q))
    write('sensitivity.csv',rows)
    write('activations.csv',times)
if __name__=='__main__':run()
