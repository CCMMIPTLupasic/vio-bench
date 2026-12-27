"""Different platform. Only frozen poses are available at the earlier stage, not a full TWIG replay."""
from locked import correction
from blend import *
from reference import align,pairs
def one(n):
    rows=[dict(r,i=int(r['i']),j=int(r['j'])) for r in read('signals/'+n+'.csv')]
    d=dict(np.load(OLD/f'extra/{n}.npz'))
    g=d['gt'];ref=d['pre'];c=json.load(open('prior.json'))
    j,i=pairs(ref[:,0],g)
    out=[]
    for tag in ('base','control','filtered'):
        v=np.zeros(len(rows)) if tag=='base'else correction(rows,c,tag=='filtered')
        x=spin(ref,rows,v)
        err=align(x[j,1:4],g[i,1:4])-g[i,1:4]
        lab=labels(n,d,x,np.zeros((len(x)-1,3)),rows)
        e=np.array([r['base']for r in lab])
        out.append(dict(route=n,model=tag,paired=len(i),ape=np.sqrt(np.mean(np.sum(err**2,axis=1))),yaw=np.sqrt(np.mean(e**2)),end_deg=v.sum(),peak_deg=max(abs(np.cumsum(v)))))
    return out
if __name__=='__main__':save('spot.csv',sum(map(one,EXTRA[-2:]),[]))
