from experiment_scale import *
PROPOSED='px_full_interval_affine'
def control(n):
    x=load(n) if n in GT else cached(n)
    targets=[]
    for j in GT:
        if n==j:continue
        h=np.load('runs/'+j+'-'+PROPOSED+'.npz')['history']
        targets.append(np.median(h[h[:,11]>0,12]))
    delta=np.median(targets)
    experiment(n,'px_fixed',x,fixed=delta)
    return dict(route=n,px=delta)
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:save('fixed_px',list(pool.map(control,GT+TEST)))
