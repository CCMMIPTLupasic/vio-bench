"""Control: all other primary SuperPoint tracks from the same pair, no dense neighbours."""
from measure import *
from nav import nav
def estimate(a):
    ix=a['ix'];K=a['K'];T=a['T']
    rot=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    pair=a['s']*100+a['t']
    order=np.argsort(pair,kind='stable')
    nn=np.full((len(ix),100),-1,dtype=np.int32)
    for g in np.split(order,np.where(np.diff(pair[order]))[0]+1):
        pool=g[a['rho'][g]>0]
        nn[g,:len(pool)]=np.where(g[:,None]==pool,-1,ix[pool])
    z=model('depth',a,ix,nn,rot)
    return transverse(dict(a,depth=z))
def compare(a,n):
    x=transverse(a);y=estimate(a)
    out=[]
    age=a['age'];ids=a['id'];pair=a['s']*100+a['t']
    lookup=np.zeros((len(a['points']),32),int)-1
    lookup[ids,age]=np.arange(len(ids))
    nxt=lookup[ids,age+1]
    for mode in ('bridge','slerp'):
        e=reference(a,mode)(a['target'])
        for sample in ['all','late','onset']:
            keep=np.isfinite(x+y+e)
            if sample=='late':keep&=age>=10
            if sample=='onset':
                keep&=(e<=2)&(nxt>=0)&np.isfinite(e[nxt])
                bad=e[nxt[keep]]>2
            else:bad=e[keep]>2
            # Aggregate individual good/bad comparisons by 1.2 s source-time block.
            p=pair[keep];sc=np.c_[x,y,a['fb']][keep]
            order=np.argsort(p)
            table=np.zeros((9,4));mixed=0
            for gr in np.split(order,np.flatnonzero(np.diff(p[order]))+1):
                pos=sc[gr[bad[gr]]];neg=sc[gr[~bad[gr]]]
                if not(len(pos) and len(neg)):continue
                diff=pos[:,None]-neg
                table[p[gr[0]]//1000]+=np.r_[len(pos)*len(neg),((diff>0)+.5*(diff==0)).sum((0,1))]
                mixed+=1
            r=table.sum(0)
            rank=r[1:]/r[0] if r[0] else np.full(3,np.nan)
            # Sensitivity to exclusion of one source-time block.
            sub=(r-table)[(r-table)[:,0]>0];diff=(sub[:,1]-sub[:,2])/sub[:,0]
            out.append(dict(route=n,mode=mode,sample=sample,N=keep.sum(),dense_available=np.isfinite(x).sum(),global_available=np.isfinite(y).sum(),
                        mixed=mixed,comparisons=int(r[0]),local=rank[0],global_score=rank[1],fb=rank[2],
                        delta_min=diff.min() if len(diff) else np.nan,delta_max=diff.max() if len(diff) else np.nan))
    return y,out
if __name__=='__main__':
    rows=[];graphs=[]
    for n in names:
        a=load(n);score,measures=compare(a,n);rows+=measures
        save('global',rows)
        def control(a,mask,ix):
            u=np.nan_to_num(score)
            mx=np.maximum(u,past(a,u))
            w=1/(1+(mx[mask]/2)**2)
            return dict(global_now=1/(1+(u[mask]/2)**2),global_max=w,global_edge=(np.bincount(ix,weights=w)/np.bincount(ix))[ix])
        for window in (30,9):graphs+=nav(n,window,control)
        save('global_nav',graphs)
