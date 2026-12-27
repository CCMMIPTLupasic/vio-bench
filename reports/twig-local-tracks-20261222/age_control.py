"""Post-hoc control. Hold the average weight by time separation constant."""
from nav import *
def controls(a,mask,ix):
    u=transverse(a)
    h=np.maximum(np.nan_to_num(u),past(a,u))[mask];w=1/(1+(h/2)**2)
    age=a['age'][mask]
    def group(g):return (np.bincount(g,weights=w)/np.maximum(1,np.bincount(g)))[g]
    pair=group(ix);avg=group(age)
    return dict(by_age=avg,pair_no_age=pair/avg)
if __name__=='__main__':
    rows=[]
    for w in [30,9]:
        for n in names:
            rows+=nav(n,w,controls);save('age_control',rows)
