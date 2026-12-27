from pathlib import Path
import urllib.request
for root in [Path.home()/'mamba/envs',Path('/usr/lib'),Path.home()/'vb']:
 pattern='*/lib/python*/site-packages/h5py' if root.name=='envs' else ('*/dist-packages/h5py' if root.name=='lib' else '*/deps/h5py')
 print([str(p) for p in root.glob(pattern)][:4])
for n in ('car_forest_sand_1','car_forest_into_ponds_short','car_urban_day_ucity_small_loop'):
 url='https://m3ed-dist.s3.us-west-2.amazonaws.com/processed/'+n+'/'+n
 try:
  with urllib.request.urlopen(url+'_stats.yaml',timeout=12) as res:print(n,res.read(330).decode())
 except Exception as e:print(e)
