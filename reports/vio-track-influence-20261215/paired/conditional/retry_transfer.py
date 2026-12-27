from pathlib import Path
import zipfile,json
with zipfile.ZipFile('e2.zip') as source,zipfile.ZipFile('e4.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k!='jobs.json':z.writestr(k,source.read(k))
 z.writestr('jobs.json',json.dumps([[ds,'power8'] for ds in ['park','garden','winter','summer']]))
Path('launch_e4.py').write_text(Path('launch_e1.py').read_text().replace("r/'e1'","r/'e4'"))
