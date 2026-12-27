from pathlib import Path
p=Path('/srv/mlteam/workspace/VIO-Benchmark/datasets/sequences')
for name in ['ROOAD','ROVER','groundtruth','prepared','raw_ros1']:
 r=p/name
 print(name,[x.name for x in r.iterdir()][:22])
 for D in list(r.iterdir())[:1]:
  if D.is_dir():print('  ',D.name,[x.name for x in D.iterdir()][:9])
