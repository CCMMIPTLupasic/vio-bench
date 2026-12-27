from gain import *
from memory import temporal
class AdaptivePrior(RobustTurn):
    def __init__(self,k):
        super().__init__(rate_correction=value())
        self.k=k
        self.i=-1
    def advance(self,pose,valid,impulse):
        if self.i>=0:self.rate_correction=self.k[self.i]
        self.i+=1
        return super().advance(pose,valid,impulse)
def configs(n,f):
    o,raw,c=data(n,f)
    cfg=json.load(open('memory.json'))
    k=temporal(o,c,**cfg)[:,1]
    white=temporal(o,c,alpha=0.,tau=1.)[:,1]
    return [('ar_gain',YawTurn(k*o['omega'],raw,True)),('hybrid',AdaptivePrior(k)),('white_hybrid',AdaptivePrior(white))]
def job(n):
    rows=[]
    for f in [0,.25,.5,.75]:
        config=configs(n,f)
        r=solve_part(n,f,config,seeds=range(421,429)if not f else [421])
        print(n,f,np.round([np.mean([s['ape']for s in r if s['model']==m]) for m,_ in config],6),flush=True)
        rows+=r
    save('runs/'+n+'_ar.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('ar_trials.csv',sum(pool.map(job,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))
