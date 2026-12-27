from replay import *
from concurrent.futures import ProcessPoolExecutor
def case(n):
    if n=='m3ed':a=load()
    else:
        with np.load(Path(os.environ.get('RECORDS','data'))/(n+'.npz'))as z:
            a={k:z[k]for k in ('T','K','gt','lever','rates','stamps','acc','live')}
            a.update({k[5:]:z[k] for k in z if k.startswith('main_')})
            obs=z['obs']
            a['obs']={k:obs[i:j].astype(float) for k,i,j in zip(z['keys'],z['cuts'][:-1],z['cuts'][1:])}
    from tools.native_joint import track_information as ti
    modes=['neighbor']+(['paired_neighbor','paired_all'] if n=='m3ed' else [])
    ref=Path(os.environ['PRE'])
    before=list(csv.DictReader(open(ref/'transfer.csv')))
    before.extend(dict(route='m3ed',**r)for r in csv.DictReader(open(ref/'probe.csv')))
    results=[]
    for mode in modes:
        old=float(next(r['ape']for r in before if r['route']==n and r['model']==mode))
        ti.enable=True;ti.sensitivities.clear()
        record=evaluate(a,mode,prefix=n+'-')
        px=np.concatenate(ti.sensitivities)
        results.append(dict(route=n,variant=mode,original=old,updated=record['ape'],gain_pct=100*(1-record['ape']/old),N=len(px),px_med=np.median(px),px95=np.percentile(px,95),paired=record['paired']))
        print(results[-1],flush=True)
    return results
if __name__=='__main__':
    Path('ct').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:
        rows=sum(pool.map(case,['m3ed','garden','park','rosario','summer','winter']),[])
    with open('comparison.csv','w')as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
