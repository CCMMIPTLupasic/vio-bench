from spatial import *
def read(name):return list(csv.DictReader(open(ROOT/(name+'.csv'))))
def report(x,y,r):
    a=[t for t in r if t['mode']==x];b=[t for t in r if t['mode']==y]
    assert len(a)==len(b) and all(all(v[k]==u[k] for k in ('series','route','poses','obs')) for v,u in zip(a,b))
    def diff(key):return np.array([100*(1-float(v[key])/float(u[key])) for v,u in zip(a,b)])
    d=diff('ape');t=diff('rpe')
    return dict(model=x,control=y,n=len(d),win=int((d>0).sum()),median=np.median(d),worst=min(d),best=max(d),median_rpe=np.median(t))
def summarize():
    rows=read('ablation')+read('temporal')+read('extra')+read('along_local')
    assert len(rows)==34*15
    print('max step',max(float(r['step']) for r in rows))
    out=[]
    for p in ['car','spot','m3ed','sand','ponds','long','spot_easy','spot_hard']:
        data=[r for r in rows if r['platform']==p or r['route']==p]
        for x,y in [('local','off'),('left_right','local'),('top_bottom','local'),('flow','local'),('temporal','off'),('temporal','local'),('temporal_local','local'),('temporal','flat'),('along','local'),('along_local','local'),('across','local'),('along_high','local'),('along_half','local'),('along_local','along')]:
            z=report(x,y,data)
            out.append(dict(platform_or_route=p,**z))
            if p in ['car','spot'] or (x,y)==('temporal','local'):print(p,x,y,z['win'],z['n'],*[round(z[m],3)for m in ['median','worst','best','median_rpe']])
    save('summary',out)
if __name__=='__main__':summarize()
