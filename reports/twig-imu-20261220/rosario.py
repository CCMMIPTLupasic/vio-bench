from stress import *
a=e.read('rosario')
rows=[]
for x in (-20,-10,-5,0,5,10,20):
    b=dict(a,stamps=a['stamps']+x*.001)
    residuals(a,b)
    key=item('rosario',('clock' if x else 'base',x,0))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=RuntimeWarning,message='.*encountered in matmul',module='.*motion_bias')
        p,_,turns=e.stream(b,'B0')
        e.validate(p,np.load(out/(key+'.npy')))
        q,_,count=e.stream(b,'G2')
    assert count==turns
    if not turns:e.validate(q,p)
    m,u=independent(a,q)
    assert abs(e.score(a,q)['ape']-u)<1.e-8
    rows.append(dict(ms=x,active_intervals=turns,ape=e.score(a,p)['ape'],without_gain=u))
    print(rows[-1],flush=True)
write('rosario.csv',rows)
