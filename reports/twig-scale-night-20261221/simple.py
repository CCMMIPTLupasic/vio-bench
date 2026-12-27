"""Estimate necessity of the stereo-only fallback without any new fit."""
from coherent import *
def variants(n):
    a=load(n);f=dict(np.load(folder/(n+'-spatial.npz')))
    rows=[]
    for retention in (1.,.05):
        tr=[trace(f['t'],f[k],retention) for k in ('all','pixel6')]
        for tag,policy,pixel in [('original','floor',0.),('optical','optical',1.),('half','optical',.5),('floor','floor',.5),('imu','optical',1e5)]:
            cue=pair_cues(f['t'],tr,pixel,policy)
            p,s=capped(a,cue,'soft');r=score(n,a,tag,p)
            if tag=='original':
                e.validate(p,np.load('paths/'+n+'-mem-'+('base' if retention==1 else 'retain0.05')+'.npz')['p'])
            rows.append(dict(**r,age=retention,avg_pct=100*np.abs(s[:,-1]).mean()))
            np.savez_compressed('paths/'+n+'-rule-'+tag+'-'+str(retention)+'.npz',p=p,s=s)
    print(n,[round(float(r['ape']),4) for r in rows],flush=True)
    return rows
if __name__=='__main__':save('simple.csv',sum(map(variants,routes),[]))
