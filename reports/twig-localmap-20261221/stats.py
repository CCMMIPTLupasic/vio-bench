from build import *
import json
def stats():
    a=read('bench4.csv')
    b={k:float(np.mean([float(r[k])for r in a])) for k in ('stereo','build','align','extra','total')}
    b['p95']=float(np.percentile([float(r['extra'])for r in a],95))
    b['success']=float(np.mean([float(r['extra'])for r in a if int(r['success'])]))
    a=read('scores/steps.csv')
    def key(r):return r['route'],r['idx']
    def picks(a,k=0,size=3):
        return {key(r):float(r['icp']) for r in a if r['hop']=='1' and int(r['size'])==size and int(r['noise'])==k and float(r['speed'])>=.5 and np.isfinite(float(r['icp']))}
    x=picks(a);y=picks(read('heading/steps.csv'));z=picks(a,size=1)
    for label,q in [('heading',y),('single',z)]:
        keys=x.keys()&q.keys()
        b[label]=[len(keys)]+[float(np.mean([t[i]**2 for i in keys])**.5)for t in (x,q)]
    p,m=picks(a,1),picks(a,-1)
    err=np.array([abs(p[i]-m[i])for i in p.keys()&m.keys()])
    b['init']=[len(err),float(np.median(err)),int((err>.5).sum())]
    g=np.load('maps/sand.npz')['grids']
    b['lower']=np.count_nonzero(g[:,50:,:,2])/np.count_nonzero(g[:,:,:,2])
    b['near']=np.count_nonzero(abs(g[:,:,:,4])>.8)/np.count_nonzero(g[:,:,:,2])
    b['orb']=[np.mean([float(r['ms'])for r in read('orb/build.csv')]),np.mean([float(r['ms'])for n in ROUTES for r in read('orb/'+n+'.csv')if r['hop']=='1'])]
    b['failed']=float(np.mean([float(r['extra'])for r in read('bench4.csv') if int(r['success'])==0]))
    for r in a:
        if int(r['size'])==3 and int(r['noise'])==0 and int(r['hop'])==1:
            assert ((key(r)in x)==(float(r['speed'])>=.5 and int(r['count'])>0))
    with open('numbers.json','w')as f:json.dump(b,f,indent=2)
    print(b)
if __name__=='__main__':stats()
