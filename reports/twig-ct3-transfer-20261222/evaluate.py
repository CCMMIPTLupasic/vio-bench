from pathlib import Path
from gate import preserve_links
from graph import *
import sys
clips=[s.split(':')[0] for s in Path('clips.txt').read_text().split()]
def graph_variants(a):
    s=a['meta']['source'].astype(int);t=a['meta']['target'].astype(int)
    valid=a['rho']>0;full=a['fb']<.5;strict=a['fb']<.25
    guard=preserve_links(s,t,valid,full)
    safe_strict=preserve_links(s,t,valid,strict)
    first=a['coords'][:,0];last=a['coords'][np.arange(len(s)),a['count']-1]
    return dict(latest=(valid,last),first=(valid,first),fb_latest=(full,last),fb_first=(full,first),
                klt=(full,a['lk']),guard=(guard,first),strict=(strict,first),safe_strict=(safe_strict,first))
def score(t,p,est):
    q=align(est,p);d=q-p
    k=np.einsum('ij,ij->',p-p.mean(0),q-q.mean(0))/np.sum((q-q.mean(0))**2)
    u,v=np.where(abs(t[:,None]-t[None,:]-2.04)<.001)
    e=d[u]-d[v]
    return dict(ape=rms(d),sim3=rms((q-q.mean(0))*k-(p-p.mean(0))),length=norm(np.diff(q,axis=0)).sum(),rpe=rms(e) if len(e)else np.nan,p95=np.percentile(norm(d),95)),q
def test(a,options,pose='gyro'):
    rows=[];paths={}
    seen={}
    for name,(mask,xy) in options.items():
        valid=mask&(a['rho']>0)
        key=(valid.tobytes(),xy[valid].tobytes())
        if key in seen:
            old=seen[key]
            rows.append(dict(rows[old],method=name))
            prev=rows[old]['method'];paths[name]=paths[prev]
            continue
        seen[key]=len(rows)
        keep,ix,i,j,t,rays,gyro,rgb,p,f=setup({**a,'rho':np.where(valid,a['rho'],0.)})
        w=2/a['meta']['uncertainty_px'][keep]**2
        R=gyro if pose=='gyro' else rgb
        x=(R[j].inv()*R[i])[ix].apply(rays(a['src'][keep]))
        q,it,step=solve(i,j,len(t),ix,x,rays(xy[keep]),R,a['rho'][keep],f,w)
        summary,aligned=score(t,p,q)
        rows.append(dict(method=name,rotation=pose,frames=len(t),total=len(a['time']),N=keep.sum(),pairs=len(i),
                        t0=t[0],t1=t[-1],ref=norm(np.diff(p,axis=0)).sum(),iter=it,step=step,**summary))
        paths[name]=np.c_[t,p,aligned]
    return rows,paths
def run(n):
    a=dict(np.load('inputs/'+n+'.npz'));variants=graph_variants(a)
    out,paths=test(a,variants)
    assert out[5]['frames']==out[7]['frames']==out[0]['frames']
    extra,_=test(a,{k:variants[k] for k in ('latest','first','fb_first','klt')},'truth')
    rows=[dict(route=n,**q)for q in out+extra]
    np.savez_compressed('paths-'+n,**paths)
    for r in rows:print(n,r['rotation'],r['method'],r['N'],r['frames'],round(r['ref'],1),*[round(r[k],4)for k in ('ape','sim3','rpe')],r['iter'],flush=True)
    save('result-'+n,rows)
    return rows
if __name__=='__main__':
    rows=sum([run(n)for n in sys.argv[1:] or clips],[])
    if not sys.argv[1:]:save('results',rows)
