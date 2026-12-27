from stress import *
def additional(n):
    a=e.read(n)
    p=accel(a)
    e.validate(p,a['live'])
    s=e.score(a,p)
    m,v=independent(a,p)
    assert m==s['paired'] and abs(v-s['ape'])<1e-8
    name=item(n,('base',0,0))
    write(out/(name+'.csv'),[dict(route=n,kind='base',level=0,seed=0,**s,updates='',ambiguous='',ratio='')])
    np.save(out/(name+'.npy'),p)
    save_clean(n,a,a['pre'])
    for c in grid():
        if c[0]=='acc':run(n,c)
if __name__=='__main__':
    for n in e.routes[6:]:additional(n)
