"""Recompute the depth of each saved KLT observation for a residual offset.
Only the target for the three-second window changes; the graph is frozen.
"""
from filters import *
def from_points(n,d):
    o=dict(np.load(OLD/f'signals/{n}-obs.npz'))
    rows=np.split(o['rows'].astype(float),o['cut'][:-1])
    fb=cams[n][0];K=o['K'];f=K.diagonal()[:2];c=K[:2,2]
    out=[];sens=[]
    for j in range(len(d['t'])):
        L=rows[j]; channels=[];response=[]
        if d['s'][j]==0.:
            out.append(0.);sens.append(np.nan);continue
        for i in [0,1]:
            R=ms.camera_rotation(*o['t'][2*j+i:2*j+i+2],o['stamps'],o['rates'],o['T'])
            if R is None:continue
            for src,dst1,r in [(i,i+1,R),(i+1,i,R.T)]:
                q=L[(L[:,0]==src)&(L[:,1]==dst1)]
                if len(q)<20:continue
                x=((q[:,2:4]-c)/f)@r[:,:2].T+r[:,2]
                z=f*(x[:,:2]-x[:,2:]*(q[:,4:6]-c)/f)
                pix=q[:,6]*fb
                pair=[];H=[]
                for ch,limit in [('wide',0),('fast',6)]:
                    off=d[ch][j,5]
                    ok=((z*z).sum(1)>limit**2)&(pix>0)&(pix+off>0)&np.isfinite(pix)
                    if sum(ok)<20:break
                    raw=fb/pix[ok];corrected=fb/(pix[ok]+off)
                    pair.append(np.median(corrected/raw-1.))
                    H.append(np.median(1./pix[ok]))
                if len(pair)==2:channels.append(pair);response.append(H)
        if channels:
            a,b=np.median(channels,axis=0)
            out.append(np.sign(a)*min(abs(a),abs(b),.20) if a*b>0 else 0.)
            sens.append(np.mean(np.median(response,axis=0)))
        else:
            out.append(0.);sens.append(np.nan)
    return np.array(out),np.array(sens)
def trial(n):
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);out=[]
    s,hh=from_points(n,d)
    np.savez(cache/f'points-{n}.npz',s=s,h=hh)
    z,h=d['z'],d['h']
    for name,b in [('point_base',estimate(z,h,'base')),('point_constant',kalman(z,h,k=0)),
                   ('point_scale',kalman(z,h)),('point_beta',kalman(z,h,True))]:
        out.append(score(n,d,a,name,b,s))
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(trial,cams)),[])
    save('points.csv',out)
