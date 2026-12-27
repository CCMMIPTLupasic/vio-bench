"""Common vertical hypotheses, one configuration per run, no GT input."""
from gravity import *
def configurations():
    yield 'current',dict(integral='ends')
    for cap in [.035,.05,.07,.10,.15,.25]:
        for span in [2.,5.,8.,12.]:
            for frame in ['visual','gyro']:
                yield f'{frame}-{cap}-{span}',dict(frame=frame,cap=cap,span=span)
    for cap in [.05,.10]:
        for smooth in [.25,.5,1.5,2.5]:
            for vel in [0.,.5,1.]:
                for tau in [5.,15.,45.]:
                    yield f'v-{cap}-{smooth}-{vel}-{tau}',dict(cap=cap,smooth=smooth,vel=vel,tau=tau)
def test():
    sets=list(configurations());out=[]
    for v in ['main','wide']:
        for n in routes:
            a=load(n,v);z=prep(a)
            for tag,cfg in sets:
                d=solve(z,**dict(dict(frame='visual'),**cfg))
                y=rotate(z['y'],d)
                out.append(evaluate(a,y,tag))
            print(n,v,flush=True)
            write('vertical.csv',out)
if __name__=='__main__':test()
