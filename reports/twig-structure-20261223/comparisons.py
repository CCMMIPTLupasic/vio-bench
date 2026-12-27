from stats_more import *
def results():
    a=read('observer/transfer')
    rand=read('observer/random')
    rows=[]
    for n in dict.fromkeys(r['route'] for r in a):
        v={r['model']:float(r['ape']) for r in a if r['route']==n}
        sims=[float(r['ape']) for r in rand if r['route']==n]
        assert len(sims)==3
        d=dict(route=n,base=v['base'],neighbor=v['neighbor'],unlimited=v['unlimited'],random=np.median(sims),
            better_than_random=sum(v['neighbor']<x for x in sims))
        for name in ('base','unlimited','random'):d['gain_vs_'+name]=100*(1-d['neighbor']/d[name])
        rows.append(d)
    save('locality',rows)
    return rows
if __name__=='__main__':
    for r in results():print(r['route'],r['better_than_random'],*[round(r['gain_vs_'+name],3) for name in ('base','unlimited','random')])
