from pathlib import Path
import zipfile,json
with zipfile.ZipFile('e3.zip') as source,zipfile.ZipFile('e5.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k!='jobs.json':z.writestr(k,source.read(k))
 jobs=[['m3ed','gateA85'],['m3ed','gateB85']]+[[ds,'gate85'] for ds in ['rosario','winter','summer','park','garden']]
 z.writestr('jobs.json',json.dumps(jobs))
Path('launch_e5.py').write_text(Path('launch_e1.py').read_text().replace("r/'e1'","r/'e5'"))
p=Path('threshold/score.py')
s=p.read_text().replace("('e1','e2','e3')","('e1','e2','e3','e5')").replace("('power8','gate90')","('power8','gate90','gate85')").replace("'gateA90','gateB90','power4'","'gateA90','gateB90','gateA85','gateB85','gate85','power4'").replace("            table.append(dict(ds=ds,gate90=", "            g=rec[ds,'gate85']\n            table.append(dict(ds=ds,gate85=g['ape_m'],gate85_step_mm=g['length_mm'],gate85_fps=g['fps'],endpoint_gate85=g['end_ape_m'],gate90=")
p.write_text(s)
