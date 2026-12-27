from pathlib import Path
import json,subprocess,hashlib,shutil,os
r=Path.home()/'vb';d=r/'balanced-20261213/balanced'
print(subprocess.getoutput('nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid --format=csv,noheader'))
print(shutil.disk_usage('/dev/shm'))
p=d.parent/'rightimages/ramdir'
print(p.read_text() if p.exists() else 'missing',p.exists() and Path(p.read_text().strip()).exists())
for folder in [d/'tools/native_joint',r/'joint-native-packet-20261212/runtime',r/'talk-live-v2/park/fast',r/'talk-live-v3/m3ed/fast']:
 print(folder)
 for name in ['revision_model.py','revisions_torch.py','live_packets.py','start.py','shared.py','late-entry.py','entry.py','late_entry.py','run_online.py','online_tracker.py']:
  a=folder/name
  if a.exists():
   print(name,hashlib.sha256(a.read_bytes()).hexdigest()[:10])
   if name in ['shared.py','late-entry.py','entry.py','late_entry.py']:
    print('\n'.join(l[:150] for l in a.read_text().splitlines() if 'revision_model' in l or 'RevisionModel' in l or 'confidence' in l and 'slam.' in l)[:750])
for ds in ['m3ed','park','winter','summer','garden','rosario']:
 old=r/('talk-live-v3' if ds=='m3ed' else 'talk-live-v2')/ds
 c=json.loads((old/'plan.json').read_text())['cases'][0]
 print(ds,c['extra_env'].get('PYTHONPATH','')[:300],Path(c['config']).exists())
print((d/'start.py').read_text().split("if s.get('stereo'):")[-1][:1150])
for exe in ['python3',str(Path.home()/'mamba/envs/leap/bin/python')]:
 print(exe,subprocess.getoutput(exe+' -c "import importlib.util; print(importlib.util.find_spec(\'clearml\'))"')[:240])
print([(x.name,x.is_dir()) for x in r.glob('*clear*')][:15])
