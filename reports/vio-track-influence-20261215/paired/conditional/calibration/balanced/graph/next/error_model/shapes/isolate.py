"""Separate effects of k and q from the same quadratic fit, using only peer data."""
from transfer import *
def split(n):
    b=load(peer[n],'main')
    datasets=[graph(b),pnp(b,peer[n])]
    c=np.mean([solve(*x[:,2:].T,'quad') for x in datasets],axis=0)
    rows=[]
    for mode in ['main','wide']:
        a=load(n,mode)
        ref=np.load(folder.parent/(n+'-'+mode+'-checked.npz'))['p']
        for tag,mask in [('k_only',[0,1,0]),('q_only',[0,0,1])]:
            p,y,h=stream(a,c*mask)
            np.testing.assert_array_equal(p[:,0],ref[:,0])
            r,_=score(n,a,p,y)
            rows.append(dict(ds=n,source=peer[n],mode=mode,model=tag,k=c[1]*mask[1],q=c[2]*mask[2],**r))
            print(n,mode,tag,round(r['ape'],6),round(r['end'],4),flush=True)
    write(n+'-isolate.csv',rows)
if __name__=='__main__':split(sys.argv[1])
