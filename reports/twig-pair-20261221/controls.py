from replay import *
FAMILY=dict(zip(ROUTES,['m3ed']*4+['fomo']*2+['rosario']))
def controls(n):
    def info(route):
        records=np.load('paths/'+route+'-rv.npz')['records']
        completed=records[records[:,2]==1]
        return np.average(np.exp(-completed[:,3:5]),axis=0,weights=completed[:,1])
    other=np.mean([info(f) for f in ROUTES if FAMILY[f]!=FAMILY[n]],axis=0)
    configs=dict(matched=dict(constant=-np.log(info(n))),other=dict(constant=-np.log(other)),
                 relative=dict(mode='relative'),inflate=dict(mode='inflate'),
                 longEM=dict(loops=30),shortEM=dict(loops=1))
    return run(n,list(configs),configs,'control-')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        result=sum(pool.map(controls,ROUTES),[])
    save('controls.csv',result)
