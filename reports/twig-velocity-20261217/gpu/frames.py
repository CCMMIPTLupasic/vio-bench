from pathlib import Path
import sys,zipfile,json,hashlib
items=json.load(sys.stdin)
root=Path('/srv/mlteam/workspace/VIO-Benchmark/datasets/sequences/prepared')
with zipfile.ZipFile(sys.stdout.buffer,'w') as z:
 for k,ds in [('grass1','Grass01'),('grass2','Grass02')]:
    p=root/ds/'mav0/cam0'
    images=[(int(t),path) for t,path in (line.strip().split(',') for line in (p/'data.csv').read_text().splitlines() if not line.startswith('#'))][2::3]
    for j,t in items[k]:
        stamp,name=images[j]
        assert stamp==t and Path(name).name==name
        data=(p/'data'/name).read_bytes()
        assert data[:2]==b'\xff\xd8' or data[1:4]==b'PNG'
        z.writestr(ds+'/'+str(j)+'-'+str(t)+('.jpg' if data[:2]==b'\xff\xd8' else '.png'),data)
