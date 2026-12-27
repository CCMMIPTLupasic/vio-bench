from evaluate import *
from rig import joint_packet as local
from learn import get,auc
def selected(item):
    n,c=item
    z=np.load('measurements/'+n+'-stencil.npz')
    flat=np.zeros(len(z['data']),bool)
    spans=dict(zip(z['keys'],zip(z['cuts'][:-1],z['cuts'][1:])))
    if c=='twig':t=load(n)['native'][:,0];engine=joint_packet
    else:t=np.load('inputs/'+n+'-klt.npz')['init'][:,0];engine=local
    orig=engine.JointStepper.step
    def capture(self,p,g,r):
        out=orig(self,p,g,r)
        if self.covariance is None:return out
        k=t.searchsorted(p[0,0]);assert t[k]==p[0,0]
        if out[1][0]:p=engine.bridge(p,g)
        _,rat,px,epi=engine.measure(p,r,self.K,self.T)
        keep,count=engine._support(rat,px,epi,self.noise)
        assert count==out[1][2]
        i,j=spans[k];flat[i:j]=keep
        return out
    with patch.object(engine.JointStepper,'step',capture):task((n,'base',c))
    np.save('fits/'+n+'-'+c+'-mask',flat);a=get(n);sel=flat[a['ids']];y=a['bad'].astype(bool)
    result=[]
    for mode in ('center','coverage','neighbors'):
        s=np.load('measurements/'+n+'-'+mode+'.npz')['p'][a['ids']]
        result.append(dict(route=n,branch=c,model=mode,N=len(y),bad=y.sum(),selected=sel.sum(),remaining=y[sel].sum(),auc=auc(y[sel],s[sel]),
                           precision=y[sel].mean(),mean_bad=s[sel&y].mean(),mean_good=s[sel&~y].mean()))
    print(n,c,len(y),y.sum(),sel.sum(),y[sel].sum(),[round(r['auc'],3)for r in result],flush=True)
    return result
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:save('selected',sum(pool.map(selected,[('m3ed','twig'),('m3ed','klt'),('sand','klt'),('ponds','klt')]),[]))
