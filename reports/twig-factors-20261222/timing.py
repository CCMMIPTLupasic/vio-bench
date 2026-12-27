"""Delay learned exclusively from camera KLT and raw IMU on six disjoint recordings."""
from fresh_run import *
P=json.load(open('rotation.json'))
DELAY=-P['klt_time'][3]
GT_DELAY=-P['ref_time'][3]
cases={'base':0.,'image':DELAY,'reverse':-DELAY,'half':DELAY/2,'double':DELAY*2,'refclock':GT_DELAY,'onlyrate':DELAY}
def trial(key):
    tag,n=key
    name=Path('rebuild')/f'{n}-{tag}.csv'
    if name.exists() and name.with_suffix('.npz').exists():return read(name)[0]
    return fresh(n,tag,cases[tag],mode='rate' if tag=='onlyrate'else 'both')
if __name__=='__main__':
    Path('rebuild').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:save('timing.csv',list(pool.map(trial,[(k,n)for k in cases for n in FOUR+SPOT+list(CAL)])))
