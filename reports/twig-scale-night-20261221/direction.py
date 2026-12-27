"""Decompose vector errors into independent changes in direction and magnitude."""
from combined import *
def offsets(n,tracks,a,h):
    j,i=e.pairs(tracks[0][:,0],a['gt']);g=a['gt'][i];t=tracks[0][j,0];t=t-t[0]
    end=t.searchsorted(t+h);s=np.flatnonzero(end<len(t));s=s[t[end[s]]-t[s]<h+.30]
    s=s[e.norm(g[end[s],1:4]-g[s,1:4])>.5];f=end[s]
    dg=g[f,1:4]-g[s,1:4]
    lengths=e.norm(dg);unit=dg/lengths[:,None]
    rg=Rotation.from_quat(g[:,4:8])
    gtrot=rg[s].inv()*rg[f]
    result=[]
    for p in tracks:
        r=Rotation.from_quat(p[j,4:8]);x=p[j,1:4]+r.apply(a['lever'])
        px=e.align(x,g[:,1:4])
        vec=px[f]-px[s];mag=e.norm(vec)
        un=vec/np.maximum(mag[:,None],1e-8)
        cross=np.cross(un,unit)
        err=vec-dg
        theta=np.arctan2(e.norm(cross),np.sum(unit*un,axis=1))
        rel=(gtrot.inv()*r[s].inv()*r[f]).magnitude()
        # A separate diagnostic normalizes the estimated length to the GT chord.
        # The angle of its direction is unchanged.
        ang=lengths*e.norm(cross);normal=mag*e.norm(cross)
        result.append(dict(count=len(f),rms_angle_deg=np.rad2deg(e.rms(theta[:,None])),median_angle_deg=np.rad2deg(np.median(theta)),rms_relative_rotation_deg=np.rad2deg(e.rms(rel[:,None])),across_m=e.rms(normal[:,None]),across_at_gt_m=e.rms(ang[:,None]),along_m=e.rms((err*unit).sum(1)[:,None]),total_m=e.rms(err),estimated_m=mag,gt_m=lengths,sine=e.norm(cross)))
    return result
def analyze(n):
    a=load(n);rows=[]
    tracks=[a['live']]+[np.load('paths/'+n+'-release-extended'+tag+'.npz')['p'] for tag in ('10','20')]
    for h in (2,10,30):
        result=offsets(n,tracks,a,h)
        for tag,z in zip(('base','10','20'),result):
            z['only_length']=e.rms((z['estimated_m']*result[0]['sine'])[:,None])
            z['only_angle']=e.rms((result[0]['estimated_m']*z['sine'])[:,None])
            rows.append(dict(route=n,tag=tag,h=h,**{k:v for k,v in z.items() if not isinstance(v,np.ndarray)}))
            if h==10:
                print(n,tag,*[round(z[k],4) for k in ('across_m','only_length','only_angle','across_at_gt_m','median_angle_deg','rms_relative_rotation_deg','total_m')])
    return rows
if __name__=='__main__':save('direction.csv',sum(map(analyze,routes),[]))
