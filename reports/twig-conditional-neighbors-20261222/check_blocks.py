import csv,numpy as np
from conditional import save
from compare import groups
def run():
    data=list(csv.DictReader(open('frame_modes.csv')))
    out=[]
    for n,c in groups:
        for floor in [10,20,30]:
            z=np.array([[float(r[k])for k in ('frame','N','before','after','pose','pose_after')]for r in data if r['route']==n and r['branch']==c and int(r['N'])>=floor])
            if not len(z):continue
            block=z[:,0].astype(int)//50
            diff=np.bincount(block,z[:,2]-z[:,3])
            pose=np.bincount(block,z[:,4]-z[:,5])
            i=np.random.default_rng(42).integers(len(diff),size=(5000,len(diff)))
            val=1-pose[i].sum(1)/diff[i].sum(1)
            lo,hi=np.percentile(val,[2.5,97.5])
            out.append(dict(route=n,branch=c,floor=floor,N=int(z[:,1].sum()),frames=len(z),share=1-pose.sum()/diff.sum(),lo=lo,hi=hi))
    save('block_check',out)
if __name__=='__main__':run()
