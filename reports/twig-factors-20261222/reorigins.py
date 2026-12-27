"""Fresh starts for the image-calibrated relative clock. Paired starts for all arms."""
from timing import *
def process(key):
    n,i=key
    name=Path('origins')/f'{n}-{i}.csv'
    if name.exists():return read(name)
    if i==0:
        results=[read('rebuild/'+n+'-'+tag+'.csv')[0] for tag in ('base','image')]
    else:
        results=[fresh(n,tag,cases[tag],start=i/32,savepath='') for tag in ('base','image')]
    assert all(int(x['poses'])==int(results[0]['poses'])and int(x['paired'])==int(results[0]['paired'])for x in results)
    save(name.with_suffix('.tmp'),results)
    name.with_suffix('.tmp').replace(name)
    return results
if __name__=='__main__':
    Path('origins').mkdir(exist_ok=True)
    order=[0,8,16,24]+[i for i in range(1,25) if i%8]
    save('origins.csv',sum(map(process,[(n,i)for i in order for n in FOUR+SPOT]),[]))
