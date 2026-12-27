from trials import *
import anchor_scale as ac
# Loose image rectangles, local sequence index. Interpolation used only for diagnosis.
black=np.array([[300,192,209,272,269],[310,140,211,230,273],[320,109,212,205,272],[330,105,211,201,275],[340,115,208,210,275],[350,190,211,264,271],[360,280,214,346,271],[380,296,210,357,255],[400,279,208,335,252],[410,264,206,326,251]])
white=np.array([[300,450,215,641,376],[310,482,215,641,371],[320,535,238,641,367],[325,611,240,641,363],[330,641,255,641,355]])
def box(k,t):
    return [np.interp(k,t[:,0],v)for v in t[:,1:].T]
def inside(frame,rows,t):
    l,top,r,b=box(frame,t);x,y=rows[:,2:4].T
    return (frame<=t[-1,0])&(x>=l)&(x<=r)&(y>=top)&(y<=b)
def masks(k,rows):
    f=k+rows[:,0]
    return inside(f,rows,black),inside(f,rows,white)
def job_mask(n='hall_night'):
    data=inputs(n); a=data[0];k=len(a['t'])//4
    start=a['cut'][k-1];idx=np.r_[0,a['cut'][k:]-start]
    out=[]
    for i in range(55):
        rows=a['rows'][start+idx[i]:start+idx[i+1]]
        b,w=masks(2*(k+i),rows)
        out.append(dict(i=i,frame=2*(k+i),rows=len(rows),dark=b.sum(),light=w.sum(),both=(b|w).sum()))
    save('rectangles',out)
    result=[]
    for where in ('cal','motion','both'):
        for target in ('black','white','both'):
            def mask(frame,r):
                b,w=masks(frame,r)
                return b if target=='black' else w if target=='white' else b|w
            orig=AnchorScale.step
            def step(self,joint,p,g,r):
                if r is None or not len(r):return orig(self,joint,p,g,r)
                frame=np.searchsorted(a['t'],p[0,0])
                m=mask(frame,r)
                def filtered(p,g,rows):
                    return raw(p,g,rows[~m] if where in ['motion','both']else rows)
                def solve(p,gyro,rows,K,T,gain,st,noise,weights,**kwargs):
                    if where in ['cal','both']:rows=rows[~m]
                    if len(rows)<noise.min_tracks:return np.zeros(2),kwargs['variance']
                    wt=joint_packet._ray_weights(rows,K,noise.ray_power)
                    return fn(p,gyro,rows,K,T,gain,st,noise,wt,**kwargs)
                raw=joint.step;fn=ac.solve
                with patch.object(joint,'step',filtered),patch.object(ac,'solve',solve):
                    return orig(self,joint,p,g,r)
            with patch.object(AnchorScale,'step',step):
                p,h=trial(data,'old',.5,write='runs/mask-'+where+'-'+target)
            cnt,v=independent(dict(live=p,gt=a['gt'],lever=np.zeros(3)),p)
            row=dict(where=where,target=target,accepted=h[:,13].sum(),ape=v,med=np.median(h[:55,6]))
            print(row,flush=True);result.append(row)
    save('masks',result)
if __name__=='__main__':job_mask()
