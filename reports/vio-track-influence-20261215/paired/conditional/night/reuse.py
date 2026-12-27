from pathlib import Path
import zipfile,json,sys
def clone(source,batch,jobs):
 with zipfile.ZipFile(source+'.zip') as src,zipfile.ZipFile(batch+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for k in src.namelist():
   if k!='jobs.json':z.writestr(k,src.read(k))
  z.writestr('jobs.json',json.dumps(jobs))
 Path('launch_'+batch+'.py').write_text(Path('launch_n2.py').read_text().replace("r/'n2'","r/'"+batch+"'"))
if __name__=='__main__':
 clone(sys.argv[1],sys.argv[2],json.loads(sys.argv[3]))
