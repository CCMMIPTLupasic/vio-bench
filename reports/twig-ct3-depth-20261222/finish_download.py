from ranges import Remote,source,ThreadPoolExecutor
from pathlib import Path
import hashlib,shutil
r=Remote(source('car_forest_tree_tunnel')+'_depth_gt.h5')
assert r.size==366925516 and r.etag=='"38a067d63ce10a5e0ca11f165cd2c92e-44"'
start=Path('start.part')
step=4*1024**2
with ThreadPoolExecutor(max_workers=5) as pool, open('depth_complete.h5','wb') as out:
    shutil.copyfileobj(start.open('rb'),out)
    for data in pool.map(lambda i:r.read_at(i,min(step,r.size-i)),range(start.stat().st_size,r.size,step)):
        out.write(data)
with open('depth_complete.h5','rb') as f:
    parts=[hashlib.md5(b).digest() for b in iter(lambda:f.read(8*1024**2),b'')]
    assert hashlib.md5(b''.join(parts)).hexdigest()==r.etag.strip('"').split('-')[0]
print('verified',r.size)
