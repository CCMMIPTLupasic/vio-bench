from locked import correction
from stress import policy
from blend import *
def one(n):
    w=Replay(n,[421]);rows=read('signals/'+n+'.csv');p,dg,dv=policy(rows)
    idx=np.array([int(r['j']) for r in rows]);ok=dg!=0
    gt=w.ref['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    st=w.ref['stamps'];t=w.b[:,0];use=(st>=max(t[0],gt[0,0]))&(st<=min(t[-1],gt[-1,0]))
    u=unit(F(st[use]).apply(w.ref['acc'][use]).mean(0))
    G=F(t.clip(gt[0,0],gt[-1,0]))
    out=[]
    c=json.load(open("prior.json"))
    for tag,q in [("base",dg*0),("visual",correction(rows,c)),("gyro",correction(rows,c,False))]:
        Q=R.from_quat(spin(w.b,rows,q)[:,4:])
        for span in (8,80,160,480):
            b=idx[idx>=span+16]
            b=b[(t[b-span]>=gt[0,0])&(t[b]<=gt[-1,0])]
            a=b-span
            e=np.rad2deg(angle(G[a]*Q[a].inv()*Q[b]*G[b].inv(),u))
            for kind,mask in [('full',np.ones(len(e),bool)),('updated',np.isin(b,idx[ok]))]:
                if kind=='updated'and span!=8:continue
                if mask.any():
                    out.append(dict(route=n,model=tag,scope=kind,seconds=span*.12,count=mask.sum(),rmse=np.mean(e[mask]**2)**.5,mean=np.mean(e[mask])))
    return out
if __name__=='__main__':save('locked_angles.csv',sum(map(one,FOUR),[]))
