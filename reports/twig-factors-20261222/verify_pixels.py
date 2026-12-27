"""Re-extract stereo and KLT for all four extra clips. Requires their original PNGs."""
from pathlib import Path
import numpy as np
from hashlib import sha256
import json
from held import NAMES,load_pixels,FR,get
from signals import save
def check(n):
    directory=FR/n
    meta=json.loads((directory/('unlabeled.json' if n=='sand2'else 'metadata.json')).read_text())
    for k in (0,1):
        digest=sha256()
        for i in range(meta['n']):
            digest.update((directory/f'{i:05d}-{k}.png').read_bytes())
        assert digest.hexdigest()==meta['cam_hashes'][k]
    fresh=load_pixels(n)
    prev=get(n)
    assert set(fresh)==set(prev)
    for k in fresh:
        np.testing.assert_array_equal(fresh[k],prev[k])
    print(n,len(prev['t']),len(prev['rows']),flush=True)
    return dict(route=n,frames=len(prev['t']),directed_matches=len(prev['rows']),maxdiff=0)
if __name__=='__main__':save('verified_pixels.csv',list(map(check,NAMES)))
