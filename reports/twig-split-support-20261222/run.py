from validate_ct import *

modes=['base','shrink','all_soft','rest_soft','random_soft','used_soft','pred_soft','both_soft']
def case(item):
    n,mode,d=item
    a=load(n)
    if d:
        for key,z in a['obs'].items():
            v=z.astype(float);v[:,6]+=d/routes[n][0]
            assert np.min(v[:,6],initial=1.)>0.
            a['obs'][key]=v
    evaluate(n,a,mode,label=f'shift{d:+.1f}' if d else 'repo')

if __name__=='__main__':
    Path('ct').mkdir(exist_ok=True)
    spec=sys.argv[1:] or modes
    cases=[(n,m,d) for d in (0,-.5,.5) for m in spec for n in routes]
    with ProcessPoolExecutor(3) as pool:list(pool.map(case,cases))
