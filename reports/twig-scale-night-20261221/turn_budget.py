"""Offline localization of integrated heading error. Never imported by the estimator."""
from attitude import *
from scipy.ndimage import gaussian_filter1d
import csv

def run(n,mode):
    a=load(n);gt=a['gt']
    p=np.load(f'paths/{n}-release-extended20.npz')['p'] if mode=='guard' else a['live']
    p=p[(p[:,0]>=gt[0,0])&(p[:,0]<=gt[-1,0])]
    t=p[:,0];tm=(t[:-1]+t[1:])*.5
    rr=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))
    pos=interp1d(gt[:,0],gt[:,1:4],axis=0)(t); orient=rr(t)
    sel=(a['stamps']>=t[0])&(a['stamps']<=t[-1])
    up=rr(a['stamps'][sel]).apply(a['acc'][sel]).mean(0);up/=np.linalg.norm(up)
    global_rot=Rotation.align_vectors(pos-pos.mean(0),p[:,1:4]-p[:,1:4].mean(0))[0]
    dx=global_rot.apply(np.diff(p[:,1:4],axis=0));dg=np.diff(pos,axis=0)
    q=global_rot*Rotation.from_quat(p[:,4:8])
    mid=lambda r:r[:-1]*Rotation.from_rotvec(.5*(r[:-1].inv()*r[1:]).as_rotvec())
    quat=(mid(orient)*mid(q).inv()).as_quat()
    angle=np.unwrap(2*np.arctan2(np.einsum('ij,j->i',quat[:,:3],up),quat[:,3]))
    angle-=angle[0]
    delta=np.diff(angle,prepend=0.)
    def score(step):
        y=np.vstack((np.zeros((1,3)),step.cumsum(0)))
        return float(e.rms(e.align(y,pos)-pos))
    def adjust(mask):
        return score(Rotation.from_rotvec(np.cumsum(delta*mask)[:,None]*up).apply(dx))
    ref_angle=np.einsum('ij,j->i',(orient[1:]*orient[:-1].inv()).as_rotvec(),up)
    dt=np.diff(t);rate=np.rad2deg(gaussian_filter1d(ref_angle/dt,.5/np.median(dt)))
    sec=tm-p[0,0]+(p[0,0]-a['head'][0,0])
    base=score(dx);all_turns=adjust(np.ones(len(dx),bool))
    old={x['component']:float(x['ape']) for x in csv.DictReader(open('attitude.csv')) if x['route']==n and x['tag']==mode}
    assert abs(base-old['estimated_all'])<1e-8 and abs(all_turns-old['reference_yaw'])<1e-8
    groups=[('all',0,np.ones(len(dx),bool))]
    for lim in (1,2,3,5,8,10):
        turn=abs(rate)>=lim
        groups.extend([('turn',lim,turn),('rest',lim,~turn)])
    for width in (10,20):
        groups.extend([('bin'+str(width),start,(sec>=start)&(sec<start+width)) for start in range(0,int(np.max(sec))+1,width)])
    # Soft alternative. Weight yaw corrections by proportion of a 1 s neighborhood in turns.
    rows=[]
    for category,level,mask in groups:
        if not mask.any():continue
        row=dict(route=n,mode=mode,category=category,level=level,seconds=dt[mask].sum(),length=e.norm(dg)[mask].sum(),turn_deg=np.rad2deg(ref_angle[mask].sum()),abs_turn=np.rad2deg(abs(ref_angle[mask]).sum()),correction_deg=np.rad2deg(delta[mask].sum()),ape=base,corrected=adjust(mask),complement=adjust(~mask),exact=all_turns)
        rows.append(row)
    trace=[dict(route=n,mode=mode,t=x,rate_dps=y,correction_deg=z,applied_m=u,ref_m=v) for x,y,z,u,v in zip(sec,rate,np.rad2deg(angle),e.norm(dx),e.norm(dg))]
    print(n,mode,'base, all, turn, rest (3)',np.round([base,all_turns,*[x['corrected'] for x in rows if x['level']==3]],3))
    return rows,trace

if __name__=='__main__':
    rows=[];trace=[]
    for n in ('sand','ponds','city','m3ed'):
        for m in ['guard','base']:
            r,t=run(n,m);rows+=r;trace+=t
    save('turn-budget.csv',rows)
    save('turn-trace.csv',trace)
