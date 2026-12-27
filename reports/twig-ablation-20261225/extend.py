import ablate as a
from ablate import *
initial=list(csv.DictReader((root/'first.csv').read_text().splitlines()))
def extra(n):
    x=read(n)
    ev={k:x.pop(k) for k in ('gt','lever','live')}
    updates=course_updates(x)
    rows=[r for r in initial if r['route']==n]
    for tag in ('F01','M','D','L'):
        p,c=replay(x,updates,tag)
        r=metric(ev,p)
        assert c['support']==rows[0]['support']
        if tag=='F01':
            np.testing.assert_allclose(p,np.load(out/(n+'-F01.npy')),atol=1.e-10,rtol=0.)
            continue
        assert all(str(v)==rows[0][k] for k,v in c.items())
        np.save(out/(n+'-'+tag+'.npy'),p)
        rows.append(dict(route=n,tag=tag,**r,pct=100*(r['ape']/float(rows[0]['ape'])-1),**c))
        print(n,tag,round(r['ape'],5),round(r['scale10'],3),flush=True)
    write(out/(n+'.csv'),rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        write(root/'metrics.csv',sum(pool.map(extra,['garden','park','rosario','winter','summer','m3ed']),[]))
