from perturb import *
if __name__=='__main__':
    cases={}
    with np.load(d/'samples.npz') as z:
        for field in z.files:
            ds,k,key=field.split('_')
            entry=cases.setdefault((ds,k),dict(ds=ds,k=int(k)))
            entry[key]=z[field]
    assert len(cases)==153
    with ProcessPoolExecutor(max_workers=4) as pool:
        result=[r for sample in pool.map(batch,cases.values()) for r in sample]
    write_csv(d/'stress_grid.csv',result)
    analyze()
