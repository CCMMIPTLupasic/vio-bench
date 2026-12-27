"""Use six independent historical slopes as fixed alternatives. No selection on APE."""
from full_est import *
from prior import CAL,value
from robust_turn import RobustTurn
def values():
    a={row['route']:float(row['pct'])/100 for row in read('calibration') if row['route'] in CAL and int(row['steps'])==10}
    assert len(a)==6
    return dict(median=value(),**{k:1/(1+v)-1 for k,v in a.items()})
def test(n):
    v=values()
    rows=solve_part(n,0,[(m,RobustTurn(rate_correction=k)) for m,k in v.items()])
    for r in rows:r.update(coefficient=v[r['model']])
    baseline=next(float(r['ape']) for r in read('additional') if r['route']==n and r['model']=='continuous' and r['start']=='0' and r['seed']=='421')
    np.testing.assert_allclose(rows[0]['ape'],baseline,rtol=0.,atol=1.e-7)
    print(n,np.round([r['ape'] for r in rows],5),flush=True)
    return rows
if __name__=='__main__':
    print(values(),flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:save('spread.csv',sum(pool.map(test,['sand','ponds','summer','city','m3ed','winter','rosario']),[]))
