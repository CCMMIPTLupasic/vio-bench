from common import *
def results(folder):
    records=[]
    for f in sorted((root/folder).glob('*.csv')):
        records.extend(read(f))
    return records
def summarize(folder,labels=None,base='current',save=True):
    rows=results(folder);cases=list(dict.fromkeys(r['case'] for r in rows));labels=labels or list(dict.fromkeys(r['model'] for r in rows))
    stats=[]
    for case in cases:
        for v in ['main','wide']:
            sub=[r for r in rows if r['case']==case and r['variant']==v]
            for n in routes:
                group=[r for r in sub if r['ds']==n]
                for label in labels:
                    if label==base:continue
                    a={int(r['rep']):r for r in group if r['model']==base}
                    b={int(r['rep']):r for r in group if r['model']==label}
                    good=sorted(a.keys()&b.keys())
                    if not good:continue
                    def vector(d,k):return np.array([float(d[i][k]) for i in good])
                    x=vector(a,'ape');y=vector(b,'ape')
                    z=100*(y/x-1.)
                    stats.append(dict(case=case,variant=v,ds=n,model=label,n=len(good),
                        ref=np.median(x),ape=np.median(y),diff=np.median(y-x),mean=np.mean(z),
                        q05=np.percentile(z,5),q50=np.percentile(z,50),q95=np.percentile(z,95),
                        win=np.mean(y<x),worst=np.max(z),
                        local=np.median(100*(vector(b,'vector10')/vector(a,'vector10')-1.))))
    if save and stats:write(folder+'-summary.csv',stats)
    return stats
def show(stats,label):
    for case in sorted(set(r['case'] for r in stats)):
        s=[r for r in stats if r['model']==label and r['case']==case]
        if s:
            print(label,case,'n',min(r['n'] for r in s),'median',np.round([r['q50'] for r in s[:6]],2),'mean',round(np.mean([r['mean'] for r in s]),2),'worst p95',round(max(r['q95'] for r in s),2))
if __name__=='__main__':
    import sys
    stats=summarize(sys.argv[1])
    for k in sys.argv[2:]:show(stats,k)
