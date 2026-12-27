from frozen_ct import *
class Gate(Rural):
    def common(self,K):
        x=(np.array([-.5,self.width-.5])-K[0,2])/K[0,0]
        if self.mode=='signed':
            h=np.array([1.,x[np.argmin(self.theta[1]*x)]])
            if h@self.theta < -1.96*np.sqrt(h@self.cov@h):return h@self.theta
        return super().common(K)
    def step(self,joint,p,g,r):
        if r is not None and len(r):
            K=joint.K
            q=(r[:,2]>K[0,2]).astype(int)+2*(r[:,3]>K[1,2])
            if np.bincount(q,minlength=4).min()<10:
                m=r.copy();m[:,6]-=self.common(K)/self.fb
                self.history.append([p[0,0],*self.theta,self.common(K),*self.cov.diagonal()])
                return joint.step(p,g,m)
        return super().step(joint,p,g,r)
def compare(n):
    import frozen_ct
    a=load(n)
    with patch.object(frozen_ct,'Rural',Gate):
        for k in ['gate','signed']:evaluate(n,a,k)
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:list(pool.map(compare,routes))
