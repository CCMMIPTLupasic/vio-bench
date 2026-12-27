from drift import *
if __name__=='__main__':
    cases=[(n,m,d,div) for div in (1,2) for d in (-.5,.5) for m in ['base','change'] for n in routes]
    with ProcessPoolExecutor(3) as pool:list(pool.map(case,cases))
