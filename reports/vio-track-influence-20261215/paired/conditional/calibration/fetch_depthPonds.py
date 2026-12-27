from pathlib import Path
import sys,zipfile,io
root=Path.home()/'vb/twig-calibration-20261216'
patterns=["lidarC/samples.npz","lidarC/summary.json","lidarC.log"]
b=io.BytesIO()
with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
 for pat in patterns:
  for x in root.glob(pat):
   if x.is_file() and x.stat().st_size<35*1024**2:
    z.write(x,str(x.relative_to(root)))
sys.stdout.buffer.write(b.getvalue())
