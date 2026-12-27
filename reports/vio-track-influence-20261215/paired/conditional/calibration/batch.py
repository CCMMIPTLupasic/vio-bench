from pathlib import Path
import sys,zipfile,json,ast
def prepare(k,ds,modes):
 template={'grass1':12,'grass2':11,'rough':13,'m3ed':34,'sand':14,'ponds':23}.get(ds,14)
 with zipfile.ZipFile('../night/n%d.zip'%template) as z:files={i:z.read(i) for i in z.namelist()}
 for p in ['hook.py','bias_joint.py','controller.py','metric_hook.py','stress.py','feedback.py','rgbd_hook.py','depth_noise.py','metric_offset.py','stages.py','bias_tracks.py','field.py','precal.py']:
  if Path(p).exists():files[p]=Path(p).read_bytes()
 if ds=='city':
  files['prepare_sand.py']=files['prepare_sand.py'].decode().replace('sand','city').encode()
 if any(v['kind']=='external' for v in modes.values()):
  files['external_bias.py']=Path('external_bias.py').read_bytes()
  with zipfile.ZipFile('external.zip') as external:files['external.npz']=external.read('tesoB/'+ds+'.npz')
 files['jobs.json']=json.dumps([[ds,v] for v in modes]).encode()
 files['modes.json']=json.dumps(modes).encode()
 x=files['runner.py'].decode().replace('twig-spatial','twig-calibration')
 x=x.replace("    fingerprint=", """    identity['plumbing']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [*dst.glob('*.py'),dst/'modes.json']}
    job['outputs']+=[str(target/'offset.txt')]
    save(target/'protocol.json',identity)
    fingerprint=""")
 x=x.replace("        a=load(out/", """        shutil.copyfile(tmp/'offset.txt',target/'offset.txt')
        assert (target/'offset.txt').stat().st_size>100
        a=load(out/""")
 assert 'plumbing' in x and 'offset.txt' in x and 'single' in x
 files['runner.py']=x.encode()
 for f,v in files.items():
  if f.endswith('.py'):compile(v,f,'exec')
 with zipfile.ZipFile(k+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for f,v in files.items():z.writestr(f,v)
 Path('launch_'+k+'.py').write_text(Path('launch_n2.py').read_text().replace("r/'n2'","r/'"+k+"'"))
if __name__=='__main__':
 prepare(sys.argv[1],sys.argv[2],{'singleJoint'+str(p):dict(kind='joint',prec=p) for p in [10,1000]})
