import numpy as np,pytest,cv2
from gate import CycleGate,preserve_links
from adapter import ObservationBank
from scipy.sparse.csgraph import connected_components
from scipy import sparse
def test_cycle():
    a=np.random.default_rng(42).integers(0,255,(192,256),dtype=np.uint8)
    g=CycleGate(window=3)
    q=np.array([[90,60],[101,112],[110,74]],np.float32)
    g.advance(2,a,[1,2,3],q)
    ids,z,e=g.advance(3,np.roll(a,1,1))
    np.testing.assert_array_equal(ids,[1,2,3]);np.testing.assert_allclose(z,q+[1,0],atol=.05)
    assert e.max()<.05
    with pytest.raises(ValueError):g.advance(5,a)
    g.advance(4,a)
    assert not len(g.advance(5,a)[0])
def test_bank():
    b=ObservationBank(10,4)
    q=np.array([[4,5],[6,7],[8,9],[3,4]],np.float32)
    b.records=[(np.array([],int),q[:0]),(np.arange(4),q)]
    s=np.array([0]*6+[1]);t=np.array([1]*7);pid=np.array([0,1,2,3,4,5,11])
    x=np.zeros((7,2));valid=np.array([1,0,1,1,1,1,1],bool)
    y,keep,passed=b.adjust(s,t,pid,x,valid,'replace')
    np.testing.assert_array_equal(keep,valid)
    np.testing.assert_array_equal(passed,[1,0,1,1,0,0,0])
    np.testing.assert_array_equal(y[passed],q[[0,2,3]])
    assert not x.any()
    _,keep,_=b.adjust(s,t,pid,x,valid,'guard')
    np.testing.assert_array_equal(keep,[1,0,1,1,0,0,1])
def test_links():
    def components(use):
        k=np.bincount(e[use],minlength=len(pairs))>=3
        i,j=pairs[k].T
        g=sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(21,21))
        _,c=connected_components(g,directed=False)
        return c[:,None]==c
    for seed in range(25):
        rng=np.random.default_rng(seed)
        pairs=np.array([(i,j)for i in range(20)for j in range(i+1,min(i+5,21))])
        e=np.repeat(np.arange(len(pairs)),rng.integers(1,10,len(pairs)))
        s,t=pairs[e].T
        v=rng.random(len(e))<.8;p=rng.random(len(e))<.45
        q=preserve_links(s,t,v,p)
        np.testing.assert_array_equal(components(q),components(v))
        assert np.all(q[v&p]) and not q[~v].any()
        np.testing.assert_array_equal(q[t<12],preserve_links(s[t<12],t[t<12],v[t<12],p[t<12]))
def test_replay():
    from evaluate import clips,graph_variants
    from prepare import combine
    from pathlib import Path
    for spec in Path('clips.txt').read_text().split():
        name,start,num=spec.split(':')
        a=dict(np.load('inputs/'+name+'.npz'))
        keys,born,src,coords,count,spread=combine(Path('runs')/(name+'-'+start),int(num))
        np.testing.assert_array_equal(coords,a['coords'])
        np.testing.assert_array_equal(count,a['count'])
        np.testing.assert_array_equal(src,a['src'])
        np.testing.assert_allclose(spread,a['meta']['uncertainty_px']**2)
        assert np.all(np.diff(a['time'])>0)
        options=graph_variants(a)
        assert np.all(np.isfinite(a['lk'][a['fb']<.5]))
        assert not np.any(options['guard'][0]&(a['rho']<=0))
def test_results():
    from evaluate import clips
    import csv
    with open('results.csv')as f:rows=list(csv.DictReader(f))
    with open('controls.csv')as f:controls=list(csv.DictReader(f))
    with open('alternative.csv')as f:extra=list(csv.DictReader(f))
    assert len(rows)==12*len(clips) and len(controls)==10*len(clips)
    assert len(extra)==3*len(clips)
    for n in clips:
        r={u['method']:u for u in rows if u['route']==n and u['rotation']=='gyro'}
        assert r['latest']['frames']==r['first']['frames']==r['guard']['frames']==r['safe_strict']['frames']
        for q in controls:
            if q['route']==n:assert all(q[k]==r['guard'][k] for k in ('frames','pairs','N'))
    for q in rows+controls+extra:
        assert float(q['step'])<1e-5 and np.isfinite(float(q['ape']))
