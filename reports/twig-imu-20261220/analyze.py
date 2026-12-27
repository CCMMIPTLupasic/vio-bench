from stress import *
def readcsv(f):
    with open(f) as stream:return list(csv.DictReader(stream))
def med(rows,k):
    return float(np.median([float(x[k]) for x in rows]))
def expected(n):
    if n in routes:return list(grid())+[('clockfixed',x,0) for x in (-20,20)]
    return [c for c in grid() if c[0] in ('base','acc')]
def audit():
    rows=[]
    for n in e.routes:
        a=e.read(n)
        for c in expected(n):
            key=item(n,c)
            file=out/(key+'.csv')
            r,=readcsv(file)
            assert (r['route'],r['kind'],float(r['level']),int(r['seed']))==(n,*c)
            p=np.load(out/(key+'.npy'))
            assert np.isfinite(p).all()
            m,v=independent(a,p)
            assert int(r['paired'])==m and abs(float(r['ape'])-v)<1e-8
            np.testing.assert_array_equal(p[:,0],a['live'][:,0])
            assert len(p)==int(r['poses'])
            if c[0]=='base':
                e.validate(p,a['live'])
                base=r.copy()
            for k in ('ape','along10','across10'):
                r['pct_'+k]=100*(float(r[k])/float(base[k])-1)
            r['base_ape']=base['ape']
            r['delta_m']=v-float(base['ape'])
            r['path_rms_change_m']=e.rms(e.align(p[:,1:4],a['live'][:,1:4])-a['live'][:,1:4])
            rows.append(r)
    assert len(rows)==216
    write(here/'trajectories.csv',rows)
    print(len(rows),'verified')
    return rows
def aggregate(rows):
    by=[];summary=[]
    for kind in ['clock','drift','locked','gyro','acc','clockfixed']:
        z=[x for x in rows if x['kind']==kind]
        for x in sorted(set(abs(float(r['level'])) for r in z)):
            group=[]
            for n in e.routes:
                samples=[r for r in z if r['route']==n and abs(float(r['level']))==x]
                if not samples:continue
                assert len(samples)==(3 if kind in ('gyro','acc') else 2)
                vals=[float(r['pct_ape']) for r in samples]
                line=dict(route=n,kind=kind,level=x,count=len(samples),base_m=float(samples[0]['base_ape']),ape_m=med(samples,'ape'),
                          pct=med(samples,'pct_ape'),lo_pct=min(vals),hi_pct=max(vals),median_absolute_pct=float(np.median(np.abs(vals))),
                          along10=med(samples,'pct_along10'),across10=med(samples,'pct_across10'),
                          ratio=med(samples,'ratio') if kind=='drift' else '',rms_change_m=med(samples,'path_rms_change_m'))
                by.append(line);group.append(line)
            rec=dict(kind=kind,level=x,n=len(group),worse=sum(r['pct']>0 for r in group),both_worse=sum(r['lo_pct']>0 for r in group),
                     median_pct=med(group,'pct'),median_abs_pct=med(group,'median_absolute_pct'),
                     along10=med(group,'along10'),across10=med(group,'across10'),
                     response=med(group,'ratio') if kind=='drift' else '',rms_change_m=med(group,'rms_change_m'))
            summary.append(rec)
            print(kind,x,rec['worse'],'med%.2f abs%.2f'%(rec['median_pct'],rec['median_abs_pct']),rec['response'],np.round([r['pct'] for r in group],2))
    write(here/'by-route.csv',by);write(here/'summary.csv',summary)
def diagnostics():
    rows=readcsv('packets.csv')
    stats=[]
    for n in e.routes:
        s=[r for r in rows if r['route']==n]
        if not s:continue
        d=np.array([float(r['error_fraction']) for r in s])
        sigma=np.array([float(r['sigma']) for r in s])
        stats.append(dict(route=n,n=len(d),signed=100*np.median(d),under=100*np.mean(d<0),
                          inside2=100*np.mean(abs(d)<=2*sigma),centered_inside2=100*np.mean(abs(d-np.median(d))<=2*sigma)))
    write(here/'signed.csv',stats)
if __name__=='__main__':aggregate(audit());diagnostics()
