"""Sand trajectory, after one rigid fit per method and after a common pre-turn fit."""
from comparison import *
from scipy.spatial.transform import Rotation
def align_from(x,y,keep):
    z=x[keep].mean(0);w=y[keep].mean(0)
    r=Rotation.align_vectors(y[keep]-w,x[keep]-z)[0]
    return lambda v:r.apply(v-z)+w
def graph():
    n='sand';a=load(n);base=a['live']
    scale=np.load('paths/sand-smooth-motion4.npz')['p'];archive=np.load('paths/sand-strict.npz');candidate=archive['p']
    steps=archive['trace']
    j,i=e.pairs(base[:,0],a['gt']);g=a['gt'][i,1:4];t=base[j,0]
    np.testing.assert_array_equal(j,np.arange(len(base)))
    positions=[x[j,1:4] for x in (base,scale,candidate)]
    aligned=[e.align(x,g) for x in positions]
    anchor_index=a['at'][j].searchsorted(-np.inf,side='right')
    active=a['at'][j]>=steps[0,0]
    offset=np.zeros(len(j));offset[active]=np.interp(a['at'][j][active],steps[:,0],np.rad2deg(steps[:,-1]))
    for k,p in enumerate(aligned):assert abs(e.rms(p-g)-e.score(a,[base,scale,candidate][k])['ape'])<1.e-8
    rows=[]
    for limit in (30,40,50,60):
        keep=t<limit
        common=align_from(positions[1],g,keep)
        after=np.array([e.norm(common(x)-g) for x in positions[1:]])
        for start,end in [(0,limit),(60,90),(90,120),(120,156),(90,156)]:
            use=(t>=start)&(t<end)
            za,zb=np.sqrt(np.mean(after[:,use]**2,axis=1))
            rows.append(dict(fit_before=limit,start=start,end=end,scale_m=za,combined_m=zb,last_scale=after[0,use][-1],last_combined=after[1,use][-1],delta=100*(zb/za-1)))
    out=[]
    for idx,stamp in enumerate(t):
        values=dict(t=stamp,anchor_time=a['at'][j[idx]] if idx>=anchor_index else '',course_deg=offset[idx])
        for key,p in zip(('gt','observer','scale','combined'),[g,*aligned]):
            values.update({key+'_'+letter:float(p[idx,d]) for d,letter in enumerate('xyz')})
            if key!='gt':values[key+'_error']=np.linalg.norm(p[idx]-g[idx])
        values.update(scale_prefix_m=after[0,idx],combined_prefix_m=after[1,idx])
        out.append(values)
    save('sand-trace.csv',out);save('sand-prefix.csv',rows)
if __name__=='__main__':graph()
