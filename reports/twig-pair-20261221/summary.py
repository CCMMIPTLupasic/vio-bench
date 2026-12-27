from replay import *
def data(file='results.csv'):
    with open(file) as h:return {(r['route'],r['model']):{k:float(v) for k,v in r.items() if k not in ('route','model')} for r in csv.DictReader(h)}
if __name__=="__main__":
    d=data()
    for m in DEFAULT[1:]:
        def attr(key,mode=m):return np.array([d[n,mode][key] for n in ROUTES])
        print(m,'APE %',attr('pct').round(3),'mean',attr('pct').mean().round(3),'p95 %',((attr('p95')/attr('p95','fixed')-1)*100).round(2))
        print('NLL gain',((attr('pred','fixed')-attr('pred'))/attr('components')).round(4))
    for n in ROUTES:
        r=np.load('paths/'+n+'-rv.npz')['records']
        print(n,'sd',np.percentile(np.exp(r[:,3:5]/2),[5,50,95],axis=0).round(3).T.flatten(),'pct max',np.mean(abs(r[:,3:5])>1.386,axis=0).round(3))
