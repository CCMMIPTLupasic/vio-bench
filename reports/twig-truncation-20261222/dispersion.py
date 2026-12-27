from run import *
from split import Split
from unittest.mock import patch

class Audit(Split):
    def __init__(self,*args):
        super().__init__(*args)
        self.samples=[]
    def step(self,joint,packet,gyro,rows):
        result=super().step(joint,packet,gyro,rows)
        if joint.covariance is None:return result
        p=joint_packet.bridge(packet,gyro) if result[1][0] else packet
        _,rat,px,epi=joint_packet.measure(p,rows,joint.K,joint.T)
        keep,count=joint_packet._support(rat,px,epi,joint.noise)
        disp=rows[:,6]*self.fb
        self.samples.append(dict(t=packet[0,0],n=count,total=len(rows),std=np.std(disp[keep]),all_std=np.std(disp),
                                 iq=np.subtract(*np.percentile(disp[keep],[75,25])),all_iq=np.subtract(*np.percentile(disp,[75,25]))))
        return result
    def summary(self,K):
        save(f'ct/{self.name}-dispersion',self.samples)
        return super().summary(K)
def check(n):
    Audit.name=n
    with patch('split.Split',Audit):
        case((n,'used_zero',0))
    p=np.load(f'ct/{n}-repo-used_zero.npz')['path']
    np.testing.assert_array_equal(p,np.load(f'ct/{n}-repo-base.npz')['path'])
    with open(f'ct/{n}-dispersion.csv')as f:rows=list(csv.DictReader(f))
    print(n,[(k,round(float(np.median([float(x[k])for x in rows])),3))for k in ('n','total','std','all_std','iq','all_iq')])
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:list(pool.map(check,routes))
