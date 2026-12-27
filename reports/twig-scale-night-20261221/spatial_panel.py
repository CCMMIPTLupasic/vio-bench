from coherent import *
import confirm
import traceback
from unittest.mock import patch
dst=Path('spatial');dst.mkdir(exist_ok=True)
def process(n,kind,rep,sign):
    fn=dst/f'{n}_{kind}_{rep:03d}_{sign}.json'
    if fn.is_file():return
    st=time.time()
    # Directly re-use generation and e.stream, replacing only the fit routine.
    import geometry
    def compute(n,D,obs,params):
        K=D['K'];fb=cams[n][0]
        out=np.full((len(obs),4,8),np.nan)
        for i,rows in enumerate(obs):
            for j,(v,r) in enumerate(pairs(rows,D['t'][2*i:2*i+3],D['stamps'],D['rates'],D['T'],K)):
                y=response(v[:,2:4],v[:,4:6],v[:,6]*fb,K,r,**params)
                if y is not None:out[i,j]=y
        return out
    with patch.object(confirm,'estimate',compute):
        a,b,f,meta=confirm.distort(n,kind,rep,sign)
    base=e.score(a,b)['ape']
    t=f['t'];tr=[trace(t,f[k]) for k in ('all','pixel6')]
    rows=[]
    for tag,policy,pixel in [('original','floor',0.),('optical','optical',1.),('half','optical',.5),('floor','floor',.5),('imu','optical',1e5)]:
        cue=pair_cues(t,tr,pixel,policy)
        p,s=capped(a,cue,'soft');r=e.score(a,p)
        rows.append(dict(**meta,method=tag,ape=r['ape'],along=r['along10'],across=r['across10'],effect=100*abs(s[:,-1]).mean(),base=base,pct=100*(r['ape']/base-1)))
    tmp=fn.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(fn)
    print(time.strftime('%H:%M:%S'),fn.stem,round(time.time()-st,2),[round(float(x['pct']),2) for x in rows],flush=True)
if __name__=='__main__':
    for rep in range(32):
        for kind in ('cluster','uniform','mixed','yaw'):
            for n in confirm.cases:
                for s in (-1,1):
                    if (dst/'stop').exists():raise SystemExit()
                    process(n,kind,rep,s)
