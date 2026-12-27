from evaluate import task,ProcessPoolExecutor,save
from pathlib import Path
import csv
groups=[('m3ed','twig'),('m3ed','klt'),('ponds','klt'),('sand','klt')]
models=['base','four','pre-center-dual','pre-full-dual','post-center-dual','post-count-dual','post-full-dual',
        'post-center-cross','post-full-cross','post-center-iso','post-full-iso','post-full-along']
def collect():
    results=[]
    for n,c in groups:
        for m in models:
            r=next(csv.DictReader(open(f'ct/{n}-{c}-{m}.csv')))
            r.pop('seconds',None)
            if m=='base':ref=r.copy()
            assert r['poses']==ref['poses'] and r['paired']==ref['paired']
            r['change']=100*(float(r['ape'])/float(ref['ape'])-1)
            results.append(r)
    save('results',results)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:list(p.map(task,[(n,m,c)for m in models for n,c in groups]))
    collect()
