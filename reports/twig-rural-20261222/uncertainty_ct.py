from frozen_ct import *
class Conservative(Rural):
    def common(self,K):
        x=(np.array([-.5,self.width-.5])-K[0,2])/K[0,0]
        H=np.c_[np.ones(2),x];d=H@self.theta
        sd=np.sqrt(np.sum((H@self.cov)*H,1))
        z=1.96 if self.mode=='envelope' else 1.
        return np.clip(0.,np.min(d-z*sd),np.max(d+z*sd))
def compare(n):
    import frozen_ct
    a=load(n)
    with patch.object(frozen_ct,'Rural',Conservative):
        for k in ['envelope','onesigma']:evaluate(n,a,k)
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:list(pool.map(compare,routes))
