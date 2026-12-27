from pathlib import Path
import zipfile,json
with zipfile.ZipFile('../gyrogroup/n3.zip') as archive:payload={n:archive.read(n) for n in archive.namelist() if n not in ['guard.py','bias_tracks.py','models.py']}
for n in ('hook.py','correction.py'):payload[n]=Path(n).read_bytes()
payload['runner.py']=payload['runner.py'].replace(b'gyro.txt',b'anchor.txt').replace(b'twig-gyrogroup-20261216',b'twig-balanced-anchor-20261216')
jobs=[[d,'singleHorizon'] for d in ['m3ed','winter','summer','rosario','garden','park']]
payload['jobs.json']=json.dumps(jobs).encode()
with zipfile.ZipFile('n5.zip','w',zipfile.ZIP_DEFLATED) as z:
    for name,value in payload.items():z.writestr(name,value)
Path('launch_n5.py').write_text(Path('../gyrogroup/launch.py').read_text().replace("r/'n2'","r/'n5'"))
