from paired import *
def collected():
    raw=[]; per=[]; summary=[]
    for n in e.routes:
        a=e.read(n)
        regs=[]
        for suffix in ['','-extra']:
            with (dest/(n+suffix+'.csv')).open() as f: regs.extend(csv.DictReader(f))
        expected='B0 C2 constant shuffle11 shuffle23 shuffle47 roll25 roll50 roll75 past lag short long norevise'.split()
        if n in e.routes[:6]:expected.extend(['first','median','graph'])
        assert sorted(expected)==sorted(r['tag'] for r in regs)
        idx={r['tag']:r for r in regs}
        for r in regs:
            t=r['tag']
            p=np.load(dest/(n+'-'+t+'.npy'))
            assert np.isfinite(p).all()
            np.testing.assert_array_equal(p[:,0],a['live'][:,0])
            m,v=independent(a,p)
            assert m==int(r['paired']) and abs(v-float(r['ape']))<1e-8
            if t in ['B0','C2']:
                e.validate(p,np.load(e.out/(n+'-'+t+'.npy')))
            for k in ('ape','along10','across10'):
                assert abs(100*(float(r[k])/float(idx[r['ref']][k])-1)-float(r['pct_'+k]))<1e-7
        raw+=regs
        for tag in ['B0','C2','constant','shuffle','roll','past','lag','short','long','norevise','first','median','graph']:
            subset=[r for r in regs if r['tag'].startswith(tag)]
            if not subset:continue
            base=subset[0]['ref']
            z=dict(route=n,tag=tag,ref=base,ref_m=idx[base]['ape'])
            for k in ['ape','pct_ape','pct_along10','pct_across10']:
                z[k]=np.median([float(x[k]) for x in subset])
            z['lo']=min(float(x['pct_ape']) for x in subset)
            z['hi']=max(float(x['pct_ape']) for x in subset)
            per.append(z)
    assert len(raw)==186
    write('all.csv',raw);write('per-route.csv',per)
    for t in dict.fromkeys(x['tag'] for x in per):
        z=[x for x in per if x['tag']==t]
        med=lambda k:float(np.median([x[k] for x in z]))
        d=np.array([x['pct_ape'] for x in z])
        rec=dict(tag=t,ref=z[0]['ref'],n=len(d),worse=int(sum(d>0)),all_repeats_worse=sum(x['lo']>0 for x in z),median=med('pct_ape'),along10=med('pct_along10'),across10=med('pct_across10'),exclude_max=np.median(np.delete(d,np.argmax(d))))
        summary.append(rec)
        print(t,rec['worse'],rec['all_repeats_worse'],round(rec['median'],3),round(rec['exclude_max'],3),np.round(d,1))
    write('summary.csv',summary)
    print(len(raw),'verified trajectories')
if __name__=='__main__':collected()
