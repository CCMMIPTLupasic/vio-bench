"""Reproduce the two main results from frozen packets and verify every recorded score."""
from experiment import task
from summary import read,metrics
from pathlib import Path
import numpy as np
if __name__=="__main__":
    table=read('metrics')
    for n in ('m3ed','klt-ponds'):
        modes=['pair_cross_point','pair_cross_neutral_past_point']
        for r in task((n,modes,'verify')):
            old=next(x for x in table if x['route']==n and x['model']==r['model'])
            assert old['checksum']==r['checksum']
            np.testing.assert_allclose(r['ape'],float(old['ape']),rtol=0,atol=1.e-6)
    assert len(table)==127
    for r in table:
        score=metrics(r['route'],r['model'])
        np.testing.assert_allclose(float(r['scale_rms']),score['scale_rms'],atol=1.e-6)
    print('Checked scale for all',len(table),'runs and APE for four replays.')
