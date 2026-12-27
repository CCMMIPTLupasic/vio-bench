from diagnose import *
from mixture import mixture,delayed
from trial import evaluate,integrate_steps,prepare
for n in ('900','2340','344','1256','1904','2872','3264','all'):
 if n=='all': start=0; end=len(t)
 else: start=int(n)//4;end=start+32
 i=slice(start,end-1);j=slice(start,end)
 a=delayed(b[i],R[i],t[j],bridge=True)
 tr=integrate_steps(V[j],a)
 ok=t[j]>=gt[0,0];ok&=t[j]<=gt[-1,0]
 m=evaluate(gt,t[j][ok],tr[ok],V[j][ok],dict(T=np.eye(4),lever=np.zeros(3)))
 print(n,round(m["ape"],3),round(m["scale"],2),round(np.linalg.norm(a[:,:3],axis=1).sum(),2))
