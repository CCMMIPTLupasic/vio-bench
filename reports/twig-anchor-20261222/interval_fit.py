from experiment_scale import *
def offsets(n):
    data=load(n) if n in GT else cached(n)
    for k in ['px_full_interval_affine','px_full_interval_keep_affine']:experiment(n,k,data)
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:list(pool.map(offsets,GT+TEST))
