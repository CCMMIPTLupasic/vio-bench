from variance_model import *
from kstate import infer
def one(n):
    w=Replay(n)
    z=dict(np.load('angular/'+n+'-main.npz'))
    np.testing.assert_allclose(z['pose'],w.b)
    w.evaluate('base');prec=[]
    for tag in ('white','bias','drift','memory','diagonal','unguarded'):
        out=infer(z,tag if tag not in ('diagonal','unguarded')else 'memory',guard=tag!='unguarded',independent=tag=='diagonal')
        Q=chain(z['u']*out[:,:1])
        b=rotate(w.b,Q)
        w.evaluate(tag,b)
        prec.append(dict(route=n,model=tag,weight=out[:,1].mean(),net=out[-1,2],peak=abs(out[:,2]).max(),sd=out[-1,3],std=out[:,4].std()))
    for r in w.results:r['pct']=100*(r['ape']/w.expected[r['seed']]-1)
    save('angular/'+n+'.csv',w.results);return w.results,prec
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:res=list(pool.map(one,ALL))
    for k,path in enumerate(('temporal_ape.csv','temporal_support.csv')):save(path,sum([x[k]for x in res],[]))
