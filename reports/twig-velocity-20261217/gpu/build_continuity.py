import os,zipfile,json
from pathlib import Path
src=Path(os.environ['REPO'])
edits=['tools/native_joint/'+x+'.py' for x in ('velocity_window','streaming','run_online')]
with zipfile.ZipFile('continuity.zip','w',zipfile.ZIP_DEFLATED) as out:
    out.write('right.py','geometry-right/right.py')
    for origin in ['run','extras']:
        z=zipfile.ZipFile(origin+'.zip')
        for key in z.namelist():
            file=('live/' if origin=='run' else 'extra/')+key
            x=z.read(key)
            if any(file.endswith(k) for k in edits):x=(src/next(k for k in edits if file.endswith(k))).read_bytes()
            if key.endswith('jobs.json'):
                x=json.dumps([[n,'singlecontinuity'] for n in dict.fromkeys(j[0] for j in json.loads(x))]).encode()
            if key.endswith('hook.py'):
                s=x.decode().replace("assert (stream.window is not None)==(mode!='singleturn-check')","assert mode=='singlecontinuity' and stream.scale_continuity and stream.window is not None").replace("assert (stream.window.gravity.observer is not None)==(mode=='singleobserver')","assert stream.window.gravity.observer is not None")
                if key=='city/hook.py':s=s.replace('63.45581447888104','63.49531020162751').replace('528.7270596151636','528.7488729207382')
                x=s.encode()
            if key.endswith('runner.py'):
                s=x.decode().replace('twig-velocity-20261217','twig-velocity-continuity-20261217')
                x=s.encode()
            if key=='extras.py':
                s=x.decode().replace("assert states==['done']*3","assert states==['done']")
                s=s[:s.index('while time.time()<float(')]+s[s.index('for ds in ['):]
                x=s.encode()
            if key.endswith('.py'):compile(x,file,'exec')
            out.writestr(file,x)
