from pathlib import Path
import zipfile,json
with zipfile.ZipFile('../../night/n16.zip') as archive:payload={n:archive.read(n) for n in archive.namelist()}
for n in ('hook.py','guard.py','bias_tracks.py','models.py'):
    payload[n]=Path(n).read_bytes()
s=payload['runner.py'].decode().replace('twig-spatial','twig-gyrogroup')
s=s.replace('    fingerprint=',"""    job['outputs'].append(str(target/'gyro.txt'))
    identity['plumbing']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dst.glob('*.py')}
    save(target/'protocol.json',identity)
    fingerprint=""")
s=s.replace('        a=load(out/',"""        shutil.copyfile(tmp/'gyro.txt',target/'gyro.txt')
        assert (target/'gyro.txt').stat().st_size>100
        a=load(out/""")
payload['runner.py']=s.encode()
for f,content in payload.items():
    if f.endswith('.py'):compile(content,f,'exec')
for key,jobs in [('n3',[('m3ed','singleBlend'),('winter','singleBlend'),('m3ed','singleOne'),('winter','singleOne')]),('n4',[(n,'singleBlend') for n in ['rosario','summer','garden','park']])]:
    payload['jobs.json']=json.dumps(jobs).encode()
    with zipfile.ZipFile(key+'.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name,content in payload.items():z.writestr(name,content)
    Path('launch_'+key+'.py').write_text(Path('launch.py').read_text().replace("r/'n2'","r/'"+key+"'"))
