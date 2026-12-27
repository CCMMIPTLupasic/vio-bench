from common import *
from tools.native_joint.gyro_tilt import GyroTilt
def run(a):
    rows=[]
    def add(model,y):
        rows.append(evaluate(a,y,model))
    z=signal(a)
    d,_,_,w=correct(a,z)
    np.testing.assert_allclose(d,a['tilt'][:,3:6],atol=1.e-9,rtol=0.)
    post=a['post'];y=rotate(post,d)
    np.testing.assert_allclose(y,a['y'],atol=1.e-7,rtol=0.)
    np.testing.assert_allclose(publish(a,y),a['p'],atol=1.e-7,rtol=0.)
    add('checked',y)
    add('no_local_vertical',post)
    add('no_both',a['pre'])
    # Keep GyroTilt. Eliminate the accelerometer's remaining use for defining up.
    fixed=R.from_quat(a['pre'][0,4:]).apply(-a['T'][:3,1])
    model=GyroTilt()
    add('no_acc',np.array([model.advance(p,g[:4],g[4]>0,fixed if k else np.zeros(3)) for k,(p,g) in enumerate(zip(a['pre'],a['gyro']))]))
    for tag,args in [('no_velocity',dict(velocity=False)),('no_speed_cut',dict(speed=1.e5))]:
        change,*_=correct(a,z,**args)
        add(tag,rotate(post,change))
    print(a['ds'],a['variant'],*[round(r['ape'],4) for r in rows],flush=True)
    stats=dict(ds=a['ds'],variant=a['variant'],n=len(w),active=int(sum(w>0)),median_weight=np.median(w[w>0]),p95_deg=np.degrees(np.percentile(norm(d),95)),rms_deg=np.degrees(np.mean(norm(d)**2)**.5))
    return rows,stats
if __name__=='__main__':
    rows=[];stats=[]
    for v in ['main','wide']:
        for n in routes:
            r,s=run(load(n,v));rows.extend(r);stats.append(s)
    write('controls.csv',rows);write('weights.csv',stats)
