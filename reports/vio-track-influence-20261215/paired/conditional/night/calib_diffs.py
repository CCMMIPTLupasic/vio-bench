from pathlib import Path
import json
r=Path.home()/'vb'
for p in [r/'talk-live-v3/m3ed/late',r/'talk-live-v2/garden',r/'balanced-20261213/balanced/tools/native_joint',r/'joint-native-packet-20261212/runtime']:
 for f in p.glob('*.py'):
  for i,l in enumerate(f.read_text().splitlines()):
   if any(k in l.lower() for k in ('onlinedepth','disp_bias','disp_offset','disp_shift','disparity_bias','bias_px','calibrated_depth_sequence')):print(f.name,i,l[:145])
for old in ['talk-live-v3/m3ed','talk-live-v2/garden']:
 p=r/old/'plan.json'
 print({k:v for k,v in json.loads(p.read_text())['cases'][0]['extra_env'].items() if any(s in k for s in ['CALIB','GYRO','DEPTH','CORR','CAM','RAY','DISP','OFFSET','SCALE','TILT'])})
