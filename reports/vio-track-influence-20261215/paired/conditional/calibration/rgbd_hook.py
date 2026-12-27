from metric_offset import OnlineOffset,solve_pair
from depth_noise import DepthScatter,residuals,z_sigma
from bias_tracks import relative_rotation
import numpy as np,inspect


def install(cfg,log):
    from tools.native_joint import online_runtime,joint_packet
    model=cfg.get('model')
    noise=cfg.get('noise')
    adapter=DepthScatter()
    if noise=='fixed':adapter.params=(.00617807,.00329739)
    depth=online_runtime.Session.depth
    def load(self,rgbd,stamp,name,image=None):
        rho,p=depth(self,rgbd,stamp,name,image)
        if cfg.get('error'):
            support=p>0
            rho=rho.copy()
            z=1./rho[support]
            err=cfg['error']
            z=((z+err.get('z',0.))*err.get('scale',1.))
            rho[support]=1./z+err.get('inverse',0.)
            assert (rho[support]>0).all()
        if noise=='fixed':
            # Convert effective distance scatter into inverse-depth information.
            s=p>0
            z=1./rho[s].astype(float)
            p=p.copy()
            p[s]=np.minimum(rgbd.max_precision,(z*z/z_sigma(z,adapter.params))**2)
        return rho,p
    online_runtime.Session.depth=load
    if noise:
        solve=joint_packet._solve
        text=inspect.getsource(solve)
        assert text.count('if noise.depth_rel:')==text.count('noise.depth_rel*norm')==1
        text=text.replace('if noise.depth_rel:', 'if True:').replace('noise.depth_rel*norm','relative(rows[:,6])*norm')
        env=dict(solve.__globals__,relative=lambda rho:z_sigma(1./rho,adapter.params)*rho)
        exec(compile(text,'<RGBD uncertainty>','exec'),env)
        joint_packet._solve=env['_solve']
    begin=online_runtime.Session.start
    def start(session,stamps,loader,pool):
        consumer=session.callback.consumer
        course=consumer.stream.course
        original=consumer.observe
        filt=OnlineOffset(horizon=30.,minimum=8,max_abs=.25 if model=='z' else .04)
        def measure(i):
            rows=original(i)
            clock=np.asarray(stamps[i:i+3],float)
            votes=[]
            for j in (0,1):
                q=rows[(rows[:,0]==j)&(rows[:,1]==j+1)]
                if noise=='auto' and len(q)>0:
                    dest=consumer.depth(i+j+1)
                    future,_,valid=consumer.sample_maps(*dest,q[:,4:6])
                    a=q[valid]
                    adapter.add(residuals(a[:,2:4],a[:,4:6],1./a[:,6],1./future[valid],consumer.K))
                if model:
                    R=relative_rotation(clock[j],clock[j+1],course.stamps,course.omega,consumer.T)
                    if R is None:continue
                    for a,b,r in [(j,j+1,R),(j+1,j,R.T)]:
                        q=rows[(rows[:,0]==a)&(rows[:,1]==b)]
                        votes.append(solve_pair(q[:,2:4],q[:,4:6],q[:,6],consumer.K,r,model=model,correct_rotation=True,parallax=3.,min_points=15))
            offset=filt.update(clock[-1],votes)
            log.write(' '.join(map(str,[i+2,offset,len(filt.history),clock[-1],len(rows),*(adapter.params or (0,0))]))+'\n')
            if not offset:return rows
            rows=rows.copy()
            if model=='z':
                z=1./rows[:,6]+offset
                rows=rows[z>.10]
                rows[:,6]=1./z[z>.10]
            else:rows[:,6]+=offset
            return rows[rows[:,6]>1.e-5]
        consumer.observe=measure
        return begin(session,stamps,loader,pool)
    online_runtime.Session.start=start
