from paired import *
def add(n):
    rows=list(csv.DictReader(open(dest/(n+'.csv'))))
    assert len(rows)==9
    a=e.read(n)
    for tag in ['first','median','graph']:
        p=bias(a,tag)
        sc=e.score(a,p)
        m,v=independent(a,p)
        assert np.isfinite(p).all() and m==sc['paired'] and abs(v-sc['ape'])<1e-8
        row=dict(route=n,tag=tag,ref='B0',**sc)
        for k in ['ape','along10','across10']:
            row['pct_'+k]=100*(sc[k]/float(rows[0][k])-1)
        np.save(dest/(n+'-'+tag+'.npy'),p)
        rows.append(row)
        print(n,tag,sc['ape'],row['pct_ape'],flush=True)
    write(dest/(n+'.csv'),rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(add,e.routes[:6]))
