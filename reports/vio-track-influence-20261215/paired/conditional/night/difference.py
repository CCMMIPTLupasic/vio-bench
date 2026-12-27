from pathlib import Path
import json
r=Path.home()/'vb'
for p in [r/'talk-live-v3/m3ed/late/late-entry.py',r/'talk-live-v2/garden/shared.py',r/'balanced-20261213/balanced/tools/native_joint/prepare_online.py']:
 print(p)
 if not p.exists():continue
 for i,l in enumerate(p.read_text().splitlines()):
  if any(k in l.lower() for k in ('disparity','bias_px','calibrat','onlinedepth','disp_','scale_correct','corrected_depth')):print(i,l[:125])
for name in ['n6/m3ed-singleNormalized','n14/sand-balanced']:
 p=r/'twig-spatial-20261216'/name/'log'
 for l in p.read_text().splitlines():
  if any(k in l.lower() for k in ('disparity','bias_px','calibrat','onlinedepth','disp_','scale_correct','corrected_depth')):print(l[:190])
