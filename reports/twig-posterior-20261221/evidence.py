from posterior import *
from scipy.special import erf
def evidence(a,t):
    up=MotionScale.update
    lookup={v:i for i,v in enumerate(t[:-1]+.5*np.diff(t))}
    state=np.zeros((len(t)-1,3))
    def record(self,nodes):
        r=up(self,nodes);j=lookup[nodes[-1].time]
        state[j]=r,self.info,self.rhs
        return r
    with patch.object(MotionScale,'update',record):
        replay(a)
    return state

if __name__=='__main__':
    for n in ROUTES:
        a,g,t,z=load(n);rec=evidence(a,t);bias,info,rhs=rec.T
        mask=info>0
        print(n,mask.sum(),np.round(np.percentile(np.stack([bias,np.sqrt(1./(info+400)),bias*np.sqrt(info+400)])[:,mask],[10,50,90],axis=1),4))
