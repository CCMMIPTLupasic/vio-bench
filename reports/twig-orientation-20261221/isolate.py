"""One-second checks. Columns beginning with gt_ are diagnostic only."""
from score import *
from scipy.interpolate import interp1d
def run_one(n):
    rows={int(r['i']):r for r in read('steps.csv')if r['route']==n and r['hop']=='1'}
    orig={int(r['i']):r for r in read('corrections.csv') if r['route']==n and int(r['j'])-int(r['i'])==1}
    d=load(n);ids=d['idx'];t=d['t'][ids];T=d['T'];C=R.from_matrix(T[:3,:3])
    ref=np.load('inputs/'+n+'-judge.npz')
    gt=ref['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=ref['stamps'];valid=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    up=unit(F(st[valid]).apply(ref['acc'][valid]).mean(0))
    tc=t.clip(gt[0,0],gt[-1,0]);G=F(tc)
    gp=interp1d(gt[:,0],gt[:,1:4],axis=0)(tc)+G.apply(T[:3,3])
    P=np.load('inputs/'+n+'-base.npy')[ids];B=R.from_quat(P[:,4:])
    pos=P[:,1:4]+B.apply(T[:3,3])
    gyro=[R.identity()]
    for x in R.from_rotvec(d['gyro']):gyro.append(gyro[-1]*x)
    gyro=R.concatenate(gyro)[ids]
    x=np.load('pairs/'+n+'.npz')['matches']
    out=[]
    for i,r in rows.items():
        j=i+1
        a=x[(x[:,0]==i)&(x[:,1]==j),2:]
        u=np.array([float(orig[i][k])for k in ('ux','uy','uz')])
        axis=(B[i]*C).inv().apply(u)
        t0=(B[i]*C).inv().apply(pos[j]-pos[i])
        true_t=(G[i]*C).inv().apply(gp[j]-gp[i])
        rb=B[i].inv()*B[j];rg=gyro[i].inv()*gyro[j];rt=G[i].inv()*G[j]
        rec=dict(route=n,i=i,base=float(r['base']),gyro=float(r['gyro']),initial=float(r['all']),far=float(r['far']))
        for k,rel,disp in [('imu',rg,t0),('gt_disp',rb,true_t),('gt_angle',rt,t0),('gt_both',rt,true_t)]:
            v=solve(a,d['K'],C.inv()*rel*C,disp,axis)
            for tag in ['all','far'] if k=='imu' else ['all']:
                ang=v[tag];col=k if tag=='all' else k+'_far'
                if k=="imu":rec[col+"_d"]=np.rad2deg(ang)
                rec[col]=yaw(G[i]*R.from_rotvec(C.apply(axis)*ang)*rel*G[j].inv(),up) if np.isfinite(ang)else np.nan
        out.append(rec)
    return out
if __name__=='__main__':
    out=sum(map(run_one,ROUTES),[]);save('isolate.csv',out)
    for n in ['total']+ROUTES:
        for cols in [['base','gyro','initial','imu','gt_disp','gt_angle','gt_both'],['base','gyro','imu','imu_far']]:
            x=np.array([[r[k]for k in cols]for r in out if n=='total' or r['route']==n])
            x=x[np.isfinite(x).all(1)]
            print(n,len(x),np.round((x**2).mean(0)**.5,4))
