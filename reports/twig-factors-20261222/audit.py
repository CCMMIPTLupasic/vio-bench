"""Verify final analysis tables with no dependency on original files."""
from summarize import *
import hashlib
def run():
    for line in Path('protocol.sha256').read_text().splitlines():
        h,s=line.split()
        assert hashlib.sha256(Path(s).read_bytes()).hexdigest()==h,s
    for table in ('first','timed','temporal_ape','temporal_starts','step_ape','retimed','transfer','held','drift_check','mediation'):
        times={}
        for r in read(table+'.csv'):
            k=tuple(r.get(tag,'') for tag in ('route','origin','seed','start','scenario','sign'))
            v=r['paired'],r.get('poses')
            assert 0<int(v[0]) and (table=='transfer'or int(v[0])<=int(v[1]))
            assert times.setdefault(k,v)==v,(table,r)
    d=read('stress_matched.csv')
    out=read('stress_summary.csv')
    count=int(out[0]['max_draw'])
    assert count%12==0
    assert len({(r['draw'],r['route'])for r in d})==len(d)
    seg=[r for r in d if 0<int(r['draw'])<=count]
    assert len(seg)==count*6
    for r in out:
        y=[k for k in seg if r['route']in ('all',k['route'])and r['scenario']in ('overall',k['scenario'])]
        pct=[100*(float(k['online'])/float(k['base'])-1)for k in y]
        np.testing.assert_allclose(geo(pct),float(r['geo']),atol=1.e-9)
        assert np.sum(np.array(pct)<0)==int(r['wins'])
    ctrl=read('controls.csv')
    assert len(ctrl)==count//12*4*9
    for r in read('control_summary.csv'):
        sub={'all':FRESH+HELD,'cars':FRESH[:4],'spot':FRESH[4:],'new':HELD}[r['set']]
        pct=[100*(float(k['online'])/float(k['fixed'])-1)for k in ctrl if r['mode']in ('all',k['mode']) and k['route']in sub]
        np.testing.assert_allclose(geo(pct),float(r['geo']),atol=1.e-9)
        assert np.sum(np.array(pct)<0)==int(r['wins'])
    for r in read('decomposition.csv'):
        np.testing.assert_allclose(sum(float(r['share_'+x])for x in ['angle','along','across']),100.,atol=1.e-8)
    for r in read('shapley.csv'):
        np.testing.assert_allclose(sum(float(r[x])for x in ('step','rot','gyro','acc')),float(r['delta']),atol=1.e-7)
    print('Checked protocol, paired counts, stress/controls, decomposition and attribution.',len(seg),len(ctrl))
if __name__=='__main__':run()
