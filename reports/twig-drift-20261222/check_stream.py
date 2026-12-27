from stress import policy
from locked import correction
from blend import *
from stream import Heading,Features
def check(n):
    w=Replay(n,[421]);rows=read('signals/'+n+'.csv')
    p,dg,dv=policy(rows)
    expected=spin(w.b,rows,correction(rows,json.load(open("prior.json"))))
    x=np.load('pairs/'+n+'.npz')['matches']
    s=Heading(w.K,w.T);F=ForceIntegral(w.ref['stamps'],w.ref['acc'])
    out=[];count=0
    for j,row in enumerate(w.b):
        m=None
        if j%8==0:m=x[(x[:,0]==j//8-1)&(x[:,1]==j//8),2:]
        F.advance(row[0],R.from_quat(row[4:]))
        out.append(s.advance(row,w.ref['pre'][j,1:4],w.raw[j-1] if j else None,F.impulse,F.second,m))
        count+=int(s.info is not None)
    a=np.array(out)
    angle=(R.from_quat(expected[:,4:])*R.from_quat(a[:,4:]).inv()).magnitude()
    delta=np.max(abs(a[:,1:4]-expected[:,1:4]))
    print(n,len(a),count,np.max(angle),delta,flush=True)
    assert np.max(angle)<1.e-8 and delta<1.e-6
    assert count==np.count_nonzero(dg)
    return dict(route=n,steps=len(a),observed=count,rad=np.max(angle),position=delta)
if __name__=='__main__':save('stream_check.csv',list(map(check,ALL)))
