from validate_ct import *
def case(item):
    n,method,d=item[:3]
    div=item[3] if len(item)>3 else 0
    a=load(n)
    if d:
        clock=a['native'][:,0]
        mid=clock[0]+(div/3)*(a['at'][-1]-clock[0]) if div else .5*(clock[0]+a['at'][-1])
        for key,z in a['obs'].items():
            if key+2>=len(clock) or clock[key+2]>a["at"][-1]:continue
            v=z.astype(float)
            mask=clock[key+v[:,0].astype(int)]>=mid
            v[mask,6]+=d/routes[n][0]
            assert np.min(v[:,6],initial=1.)>0.
            a['obs'][key]=v
    evaluate(n,a,method,label=(f'jump{div}@' if div else 'jump')+f'{d:+.1f}' if d else 'repo')
if __name__=='__main__':
    cases=[(n,m,d) for d in (0,-.5,.5) for m in (sys.argv[1:] or ['change','base','all_soft','compete']) if d or m in ('change','compete') for n in routes]
    with ProcessPoolExecutor(3) as pool:list(pool.map(case,cases))
