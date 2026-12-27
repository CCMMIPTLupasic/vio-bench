import os,subprocess,json
from pathlib import Path
r=Path.home()/'vb'
lib=r/'track-geometry-20261211-090236/driver-libs'
print(subprocess.getoutput("cat /proc/driver/nvidia/version; ls -l "+str(lib)+" | head -15"))
os.environ['LD_LIBRARY_PATH']=str(lib)
print(subprocess.getoutput('nvidia-smi --query-gpu=name,memory.free,utilization.gpu --format=csv; nvidia-smi --query-compute-apps=pid --format=csv,noheader'))
for ds in ['m3ed','park','winter','summer','garden','rosario']:
 old=r/('talk-live-v3' if ds=='m3ed' else 'talk-live-v2')/ds
 cmd=json.loads((old/'command.json').read_text())
 root=Path(cmd[cmd.index('--asl')+1])
 print(ds,cmd[2],Path(cmd[2]).exists(),root.exists(),end=' ')
 p=root/'depth-manifest.json'
 if p.exists():
  a=json.loads(p.read_text())['source']
  print(str(a)[:260],(Path(a.get('asl','-'))/'mav0/cam1/data').exists())
 else:print()
print("clearml:",(r/'track-geometry-20261211-090236/tools/gpu_handoff/tracking_log.py').exists())
for f in [r/'joint-native-packet-20261212/runtime/revision_model.py', r/'joint-native-packet-20261212/runtime/revisions_torch.py']:
 print('\n'.join(l[:140] for l in f.read_text().splitlines() if 'membership' in l or 'motion' in l or 'canonical(' in l))
