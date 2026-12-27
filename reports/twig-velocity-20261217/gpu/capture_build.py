from pathlib import Path
import zipfile,json
with zipfile.ZipFile('extras.zip') as f,zipfile.ZipFile('captures.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in f.namelist():
    if '/' not in name:continue
    ds,k=name.split('/',1)
    rgb=ds in ('grass1','grass2','rough')
    if not rgb and k not in ('jobs.json','runner.py','hook.py'):continue
    data=f.read(name)
    if k=='hook.py':
        data=data.decode().replace('    start=online_runtime.Session.start',"    original=mode\n    mode=mode.removesuffix('-capture')\n    start=online_runtime.Session.start").replace("        print('INSTALLED',mode,","        if original.endswith('-capture'):\n            from capture_hook import attach\n            attach(consumer)\n        print('INSTALLED',original,").encode()
        z.write('capture_hook.py',ds+'/capture_hook.py')
    if k=='runner.py':
        data=data.decode().replace("mode[6:]","mode[6:].removesuffix('-capture')").replace("        count,ape=score(ds,p)","        if mode.endswith('-capture'):shutil.copyfile(tmp/'window-input.npz',target/'window-input.npz')\n        count,ape=score(ds,p)").encode()
    if k=='jobs.json':data=json.dumps(([] if rgb else json.loads(data))+[[ds,'singleobserver-capture']]).encode()
    if k.endswith('.py'):compile(data,k,'exec')
    z.writestr(name,data)
