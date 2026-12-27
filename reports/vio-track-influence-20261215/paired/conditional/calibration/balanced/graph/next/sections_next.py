from diag import *
for n in ('winter','summer','m3ed','rosario'):
 a=case(n)
 t,q,y,e,up=trajectory(a)
 p=a['p'];r=Rotation.from_quat(p[:,4:]);h=np.load('../../'+n+'.npz')['profile']
 t0=p[0,0]; t1=a['native'][h[:,0].astype(int),0]-t0
 acc=a['acc'];wt=a['stamps']-t0
 track=a['native'];steps=norm(np.diff(track[:,1:4],axis=0))
 print(n,'time travel est err change enderr yawrad n_anchors scales frac_low vel acc')
 for start in range(0 if n!='rosario' else 150,int(t[-1]),5):
    m=(t>=start)&(t<start+5)
    if m.sum()<3:continue
    o=(t1>=start)&(t1<start+5)
    if not o.any():continue
    w=(wt>=start)&(wt<start+5)
    gt=y[m][-1]-y[m][0];pred=q[m][-1]-q[m][0]
    omega=np.linalg.norm(a['rates'][w],axis=1)
    print(start,*np.round([np.linalg.norm(gt),np.linalg.norm(pred),np.linalg.norm(pred)-np.linalg.norm(gt),np.linalg.norm(pred-gt),np.linalg.norm(e[m][-1]),np.mean(omega),np.median(h[o,3]),np.mean(h[o,2]),np.mean(h[o,3]<10),np.mean(norm(acc[w]))],3))
