from temporal import *
def extra(task):
    s,n=task
    modes=['half','low','across','along']
    if (s,n)==('test','sand'):modes+=['flat']
    return run((s,n,modes))
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        out=sum(pool.map(extra,cases()),[])
    prior=list(csv.DictReader(open('temporal.csv')))
    fix=next(r for r in out if r['mode']=='flat')
    save('temporal',[fix if (x['series'],x['route'],x['mode'])==('test','sand','flat') else x for x in prior])
    save('extra',[r for r in out if r['mode']!='flat'])
