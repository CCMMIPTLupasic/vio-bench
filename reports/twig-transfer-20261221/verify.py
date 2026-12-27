from summary import *
from pathlib import Path
from compare import results
from trace_turn import dataset,poses,value,RobustTurn
import sys
a=matrix('means')
for f in ['factor','validation']:
    rows=read(f)
    assert len(rows)==7*11*4 and len(set((x['route'],x['model'],x['seed'],x['start']) for x in rows))==len(rows)
    for x in rows:
        k=x['route'],x['model']
        assert np.isfinite(float(x['ape']))
        if x['start']=='0' and x['seed']=='421':
            label={'open_w':'nogate','solo_w':'solo','weighted':'fill_w','gyro_gap':'fill_g'}.get(k[1])
            if label:
                row=matrix('transfer' if label in ['nogate','solo'] else 'gap_scores')[k[0],label]
                np.testing.assert_allclose(float(x['ape']),float(row['ape']),rtol=0.,atol=1.e-7)
results(read('validation'))
for k,r in matrix('means').items():
    np.testing.assert_allclose(float(r['ape']),float(a[k]['ape']),rtol=0.,atol=1e-8)
s=[r for r in read('strata') if r['route']=='pooled']
assert sum(int(float(r['n'])) for r in s[1:4])==3850
for k in ['softpoint_sse','base_sse']:
    np.testing.assert_allclose(float(s[0][k]),sum(float(r[k])for r in s[1:4]))
for n in ROUTES:
    v,ref=dataset(n)
    cache=np.load('cache/'+n+'.npz')
    for m,key in [('base','base'),('weight','softpoint')]:
        k=len(v[key])//2
        u,tr=poses(dict(ref,pre=ref['pre'][:k+1]),v[key][:k],RobustTurn(rate_correction=value()))
        np.testing.assert_allclose(u,cache[m+'_us'][:k+1],atol=1.e-10,rtol=0)
        np.testing.assert_allclose(tr[1:],cache[m+'_angle'][:k],atol=1.e-10,rtol=0)
    print(n,'prefix verified')
print('OK')
