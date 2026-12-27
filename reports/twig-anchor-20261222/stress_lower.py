from experiment_scale import *
def case(n):
    x=load(n);runs=[]
    for b in [-.5,.5]:
        p,h=experiment(n,'px_full_interval_lower_affine',x,False,b)
        k,ape=independent(dict(live=x[1],gt=x[0]['gt'],lever=np.zeros(3)),p)
        z=np.load('runs/'+n+'-px_full_interval_lower_affine.npz')['history']
        mask=(h[:,11]>0)&(z[:,11]>0)
        diff=(h-z)[mask,10]
        runs.append(dict(route=n,injection=b,median_shift=np.median(diff),median_abs_error=np.median(abs(diff-b)),response=np.median(diff)/b,ape=ape,valid=mask.sum()))
    return runs
if __name__=='__main__':
    save('injected_lower',[r for n in cars for r in case(n)])
