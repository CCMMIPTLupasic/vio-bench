from validate_ct import *
def case(n):
    for shift in (-.5,.5):
        a=load(n)
        for key,z in a['obs'].items():
            v=z.astype(float);v[:,6]+=shift/routes[n][0]
            assert np.min(v[:,6],initial=1.)>0.
            a['obs'][key]=v
        for mode in ('base','apply'):
            evaluate(n,a,mode,label=f'shift{shift:+.1f}')
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:list(pool.map(case,routes))
