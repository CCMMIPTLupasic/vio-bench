from contrast import *
def split(n):
    rows=[];lid=[]
    a=load(n);ids=a['id'];age=a['age'];pair=a['s']*100+a['t']
    m=transverse(a);prior=past(a,m)
    lookup=np.zeros((len(a['points']),32),int)-1
    lookup[ids,age]=np.arange(len(ids))
    nxt=lookup[ids,age+1]
    gap=norm(a['target']-a['depth'][:,:2])
    for mode in ('slerp','bridge'):
        err=reference(a,mode)
        e=err(a['target'])
        ref=lidar(n,a,mode)
        for label,pred in [('klt',a['target']),('depth',a['depth'][:,:2])]:
            full=norm(pred-ref);orth=err(pred)
            along=np.sqrt(np.maximum(0,full**2-orth**2))
            q=np.isfinite(full+orth+a['depth'][:,0])
            lid.append(dict(route=n,mode=mode,method=label,N=q.sum(),epe=full[q].mean(),cross=orth[q].mean(),along=along[q].mean()))
        for sample in ['all','late','future','onset']:
            q=np.isfinite(e+m)
            if sample=='late':q&=age>=10
            if sample in ('future','onset'):
                q&=(nxt>=0)&np.isfinite(e[nxt])
                if sample=='onset':q&=(e<=2)
                bad=e[nxt[q]]>2
            else:bad=e[q]>2
            comp=lambda x:within(pair[q],x[q],bad)
            rows.append(dict(route=n,mode=mode,sample=sample,N=q.sum(),bad=bad.mean(),gap=comp(gap),
                   cross=comp(m),maxhist=comp(np.maximum(prior,m)),prior=comp(prior),fb=comp(a['fb'])))
    return rows,lid
if __name__=='__main__':
    out=[split(n)for n in names]
    save('residual',[r for x in out for r in x[0]])
    save('components',[r for x in out for r in x[1]])
