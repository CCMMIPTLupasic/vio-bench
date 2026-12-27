from compare import groups,save,task,ProcessPoolExecutor,csv
models=['shift-normal-plain','shift-xy-plain','shift-normal-weighted','shift-xy-weighted']
def collect():
    results=[]
    for n,c in groups:
        for m in ['base','post-full-dual',*models]:
            r=next(csv.DictReader(open(f'ct/{n}-{c}-{m}.csv')))
            r.pop('seconds',None)
            if m=='base':ref=r.copy()
            assert r['poses']==ref['poses'] and r['paired']==ref['paired']
            r['change']=100*(float(r['ape'])/float(ref['ape'])-1)
            results.append(r)
    save('shifted',results)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as p:list(p.map(task,[(n,m,c)for m in models for n,c in groups]))
    collect()
