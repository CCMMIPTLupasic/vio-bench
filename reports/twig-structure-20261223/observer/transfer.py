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
    modes=['base','neighbor','unlimited']
    if n=='m3ed':modes+=['paired','paired_neighbor','local','source','target_only','paired_local']
    if os.environ.get("MATCHED"):modes=["random421","random422","random423"]
    if os.environ.get("BUDGET"):modes=["budget"]
    rows=[dict(route=n,**evaluate(a,m,prefix=n+'-')) for m in modes]
    with open('ct/'+n+('-random' if os.environ.get('MATCHED') else '-budget' if os.environ.get('BUDGET') else '')+'.csv','w')as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    return rows
if __name__=='__main__':
    Path('ct').mkdir(exist_ok=True)
    with ProcessPoolExecutor(2)as pool:results=list(pool.map(case,sys.argv[1:] or ['m3ed','summer','winter','rosario','garden','park']))
    with open('random.csv' if os.environ.get('MATCHED') else 'budget.csv' if os.environ.get('BUDGET') else 'transfer.csv','w')as f:
        writer=csv.DictWriter(f,results[0][0]);writer.writeheader()
        for block in results:writer.writerows(block)
