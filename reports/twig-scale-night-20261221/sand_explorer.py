"""Generate an offline, interactive route diagnostic with real M3ED frames."""
import base64,csv,json
from pathlib import Path
import numpy as np
frames=sorted({*range(0,1293,15),125,625,1292})
def create():
    sample=list(csv.DictReader(open('sand-trace.csv')))
    data=[{k:round(float(v),5) for k,v in x.items() if v} for x in sample]
    assert len(data)==1293
    keys=['gt','scale','combined','observer']
    xyz=[np.array([[v[label+'_'+ax] for ax in 'xyz'] for v in data]) for label in keys]
    center=xyz[0].mean(0)
    _,_,axes=np.linalg.svd(xyz[0]-center,full_matrices=False)
    for k,coords in zip(keys,xyz):
        for v,xy in zip(data,np.einsum('ij,kj->ik',coords-center,axes[:2])):
            v[k]=np.round(xy,3).tolist()
            for ax in 'xyz':del v[k+'_'+ax]
    pics={i:base64.b64encode(Path(f'frames/sand/{i:05d}-0.png').read_bytes()).decode() for i in frames}
    html=Path('explore-template.html').read_text().replace('__DATA__',json.dumps(data,separators=(',',':'))).replace('__IMAGES__',json.dumps(pics,separators=(',',':')))
    Path('TWIG-Sand.html').write_text(html)
if __name__=='__main__':create()
