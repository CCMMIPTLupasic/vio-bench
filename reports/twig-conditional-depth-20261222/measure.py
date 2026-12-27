from common import *
from bridge import bridge,Slerp
from scipy.stats import rankdata

def reference(a,mode):
    g=a['gt'];t=a['time'];T=a['T'];K=a['K'];s=a['s'];j=a['t']
    body=bridge(a,t) if mode=='bridge' else Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(t)
    p=np.column_stack([np.interp(t,g[:,0],x)for x in g[:,1:4].T])+body.apply(T[:3,3])
    cam=body*Rotation.from_matrix(T[:3,:3])
    ray=np.c_[(a['src']-K[:2,2])/np.diag(K)[:2],np.ones(len(s))]
    x=(cam[j].inv()*cam[s]).apply(ray);motion=cam[j].inv().apply(p[s]-p[j])
    b=x[:,:2]/x[:,2:]*np.diag(K)[:2]+K[:2,2]
    h=(motion[:,:2]*x[:,2:]-motion[:,2:]*x[:,:2])*np.diag(K)[:2]
    ok=(norm(motion)>.02)&(norm(h)>1.e-7)&(x[:,2]>.1)
    n=h[:,::-1]*[1,-1]/np.maximum(1.e-10,norm(h)[:,None])
    return lambda v:np.where(ok,abs(dot(n,v-b)),np.nan)

def within(pair,score,bad):
    # Rank by score within pair, count positive/negative combinations, half for ties.
    _,g=np.unique(pair,return_inverse=True)
    total=np.bincount(g)
    pos=np.bincount(g,weights=bad)
    # Exact within-group tie handling using a structured compound rank.
    fields=np.rec.fromarrays([g,score],names='g,v')
    r=rankdata(fields)-(total.cumsum()-total)[g]
    denominator=(pos*(total-pos)).sum()
    return (np.sum(r[bad])-np.sum(pos*(pos+1)/2))/denominator if denominator else np.nan

def metrics(n):
    a=load(n);s=a['s'];t=a['t'];age=a['age'];ids=a['id'];pair=s*100+t
    records=[];history=[];accum=[]
    c=dict(route=n,points=len(np.unique(ids)),N=len(s),sparse5=sum(a['small']>=5),dense5=sum((a['nn']>=0).sum(1)>=5),aff=np.isfinite(a['aff'][:,0]).sum(),long10=sum(age>=10),long20=sum(age>=20))
    for mode in ('slerp','bridge'):
        err=reference(a,mode)
        e=err(a['target'])
        for kind in ('aff','hom','depth'):
            pred=a[kind][:,:2];score=a[kind][:,4]
            gap=norm(pred-a['target']);el=err(pred)
            prior=past(a,score)
            memory=np.maximum(np.nan_to_num(score),prior)
            for tag,group in [('all',age>0),('late',age>=10),('early',age<=3),('graph',(a['rho']>0))]:
                q=group&np.isfinite(el);bad=e[q]>2
                comp=lambda x:within(pair[q],x[q],bad)
                r=dict(route=n,mode=mode,method=kind,sample=tag,N=q.sum(),available=group.sum(),error2=bad.mean(),
                    median_gap=np.median(gap[q]),klt=e[q].mean(),local=el[q].mean(),wins=np.mean(el[q]<e[q]),
                    gap=comp(gap),instant=comp(score),maxhist=comp(memory),fb=comp(a['fb']),prior=comp(prior))
                records.append(r)
            # Evaluate the next observation of the same track. No future inputs in the score.
            lookup=np.zeros((len(a['points']),32),int)-1
            lookup[ids,age]=np.arange(len(ids))
            nxt=lookup[ids,age+1]
            for sample,group in [('all',age>0),('late',age>=9),('onset',e<=2)]:
                q=(nxt>=0)&np.isfinite(e[nxt])&np.isfinite(score)&group
                bad=e[nxt[q]]>2
                comp=lambda x:within(pair[q],x[q],bad)
                history.append(dict(route=n,mode=mode,method=kind,sample=sample,N=q.sum(),bad=bad.mean(),
                    gap=comp(gap),instant=comp(score),maxhist=comp(memory),fb=comp(a['fb'])))
            for end in (5,10,20,30):
                q=np.where((age==end)&np.isfinite(score)&np.isfinite(e))[0]
                first=lookup[ids[q],1];sel=np.isfinite(score[first])&np.isfinite(e[first]);q=q[sel];first=first[sel]
                if not len(q):continue
                accum.append(dict(route=n,mode=mode,method=kind,age=end,N=len(q),
                    d1=np.median(gap[first]),dt=np.median(gap[q]),e1=np.median(e[first]),et=np.median(e[q]),
                    z1=np.median(score[first]),zt=np.median(score[q])))
    return c,records,history,accum

if __name__=='__main__':
    out=[metrics(n)for n in names]
    save('coverage',[x[0]for x in out])
    for i,k in enumerate(['metrics','future','drift'],1):save(k,[r for x in out for r in x[i]])
