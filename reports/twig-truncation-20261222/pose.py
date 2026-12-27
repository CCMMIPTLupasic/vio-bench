from run import *
if __name__=='__main__':
    cases=[(n,'pose-'+m,0)for m in ('raw','quantile','moment','gauss') for n in routes]
    with ProcessPoolExecutor(2) as pool:list(pool.map(case,cases))
