from pathlib import Path
import json,shutil,subprocess
r=Path.home()/'vb'
d=r/'talk-live-v2'/'rosario'
print('cmd',json.loads((d/'command.json').read_text()))
c=json.loads((d/'plan.json').read_text())['cases'][0];print('spec',c.get('config'),c.get('extra_env',{}).get('PYTHONPATH'))
print('spec2',next(x for x in json.loads((r/'balanced-20261213/balanced/config.json').read_text())['runs'] if x['ds']=='rosario'))
for p in (Path.home()/'mamba/envs').glob('*/lib/python*/site-packages/rosbags'):print(p)
p=Path('/srv/mlteam/workspace/VIO-Benchmark/datasets/sequences')
print('manifest', (p/'prepared/Grass01/manifest.json').read_text()[1700:3150])
for ds in ['Grass01','Grass02','Z-Rough-Road01']:
 a=p/'prepared'/ds
 for file in ['mav0/imu0/data.csv','mav0/cam0/data.csv','evaluation/groundtruth.tum']:
  t=(a/file).read_text().splitlines();print(ds,len(t),t[1][:95],t[-1][:48])
print('shm',shutil.disk_usage('/dev/shm'))
