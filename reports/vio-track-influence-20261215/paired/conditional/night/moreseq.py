from pathlib import Path
p=Path('/srv/mlteam/workspace/VIO-Benchmark/datasets/sequences')
for root in ['ROOAD/prepared','ROVER/prepared','prepared']:
 for name in sorted((p/root).iterdir()):
  if name.is_dir():
   print(name,[(f.name,len(list((f/'data').glob('*')))) for f in (name/'mav0').glob('*')])
   if name.name=='Grass01': print((name/'calibration.yaml').read_text()[:1800], [f.name for f in (name/'evaluation').glob('*')])
