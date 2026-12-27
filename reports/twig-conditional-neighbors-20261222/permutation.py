from evaluate import *
def case(seed):
    a=load('m3ed')
    rng=np.random.default_rng(seed)
    factors0=factors('m3ed','four')
    obs=a['obs']
    for k,w in factors0.items():
        r=obs[k]
        for i,j in [(0,1),(1,0),(1,2),(2,1)]:
            use=(r[:,0]==i)&(r[:,1]==j)
            w[use]=rng.permutation(w[use])
    a['factors']=factors0
    evaluate('m3ed',a,f'shuffle{seed}','twig')
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(case,range(30)))
