from diag import *
for n in ('winter','summer','rosario','m3ed','park','garden'):
 a=case(n)
 t,q,y,e,up=trajectory(a)
 steps=10
 lag=t.searchsorted(t+steps); s=np.flatnonzero(lag<len(t));d=y[lag[s]]-y[s];pred=q[lag[s]]-q[s];m=norm(d)>1.
 s=s[m];ph=d[m];px=pred[m]
 pro=ph-(ph@up)[:,None]*up
 pred=px-(px@up)[:,None]*up
 angles=np.degrees(np.arctan2(np.cross(pro,pred)@up,np.sum(pro*pred,axis=1)))
 print(n,'yaw/magnitude%')
 for start in range(0,int(t[-1]),10 if n in ('winter','summer','m3ed') else 20):
    m=(t[s]>=start)&(t[s]<start+(10 if n in ('winter','summer','m3ed') else 20))
    if m.sum()<2:continue
    print(start,*np.round([np.median(angles[m]),np.median(norm(px[m])/norm(ph[m])-1)*100],2),end=' | ')
 print()
