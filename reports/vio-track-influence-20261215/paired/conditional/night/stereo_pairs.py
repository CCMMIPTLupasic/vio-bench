"""Measure raw rectified SGBM disparity at logged source pixels, without storing any images."""
from pathlib import Path
import subprocess,sys,os
r=Path.home()/'vb'
d=r/'twig-spatial-20261216'
code="""import json,sys,io,zipfile,cv2,numpy as np
from pathlib import Path
from tools.native_joint.stereo_input import matcher
cv2.setNumThreads(1)
r=Path.home()/'vb'
d=r/'twig-spatial-20261216'
with zipfile.ZipFile(sys.stdout.buffer,'w',zipfile.ZIP_DEFLATED) as z:
 for name in ['m3ed','sand','ponds']:
    f=next(d.glob('n*/'+name+'-capture/fresh.npz'),None)
    if f is None:continue
    a=np.load(f)
    rows=a['rows']
    p=r/'tracked-depth-bench-20261116/runs/prepared/m3ed' if name=='m3ed' else d/('m3ed-'+name)/'images'
    m=json.loads((p/'depth-manifest.json').read_text())
    root=Path(m['source']['asl'])
    s=matcher(m['source']['sgbm'])
    clock=a['clock']
    arr=np.zeros(len(rows),dtype=np.float32)
    seq=np.argsort(rows[:,0])
    for ids in np.split(seq,np.where(np.diff(rows[seq,0])>0)[0]+1):
        k=int(rows[ids[0],0])
        b=m['frames'][k]
        assert abs(b['image_timestamp_ns']*1.e-9-clock[k])<1.e-6
        im=[cv2.imread(str(root/('mav0/cam'+str(j)+'/data')/b['image']),0) for j in (0,1)]
        assert all(q is not None and q.shape==(400,640) for q in im)
        disp=s.compute(*im).astype(np.float32)/16.
        u,v=np.rint(rows[ids,3:5]).astype(int).T
        arr[ids]=disp[v.clip(0,399),u.clip(0,639)]
    data=io.BytesIO()
    np.save(data,arr)
    z.writestr(name+'-disparity.npy',data.getvalue())
"""
env=dict(os.environ,PYTHONPATH=f'{r}/balanced-20261213/balanced',CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
subprocess.run([str(r.parent/'mamba/envs/leap/bin/python'),'-c',code],check=True,cwd=d,env=env)
