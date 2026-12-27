from pathlib import Path
import shutil
r=Path('/srv/mlteam/workspace')
for d in [r,r/'VIO-Benchmark/datasets',Path.home()/'vb']:
 print(d,[x.name for x in d.iterdir() if d!=Path.home()/'vb' or any(n in x.name.lower() for n in ('rgbd','euroc','scout','grass','bag','mav','tum'))][:52],shutil.disk_usage(d).free//2**20)
root=r/'VIO-Benchmark/datasets/sequences'
for ds in ['Grass01','Grass02','Z-Rough-Road01']:
 p=root/'prepared'/ds/'manifest.json'
 print(ds,[x.strip()[:132] for x in p.read_text().splitlines() if any(y in x for y in ('depth','camera/','image_raw'))][:25])
