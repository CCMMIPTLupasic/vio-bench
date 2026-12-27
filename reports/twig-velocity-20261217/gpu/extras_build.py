from pathlib import Path
import zipfile,json,os
night=Path(os.environ['DAY'])/'../../../../../../night'
cal=night.parent/'calibration'
main=zipfile.ZipFile('run.zip')
with zipfile.ZipFile('extras.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.write('extras.py')
 for i,ds in enumerate(['grass2','grass1','rough','city','sand','ponds']):
    stereo=i>=3
    with zipfile.ZipFile(night/('n14.zip' if stereo else 'n12.zip')) as old:
        prev=old.read('runner.py').decode()
        if not stereo:
            for n in ['grass.py','compressed.py']:z.writestr(ds+'/'+n,old.read(n))
        else:
            prep=old.read('prepare_sand.py').decode().replace("r=dst.parent/'m3ed-sand'","import os\n r=Path(os.environ['CAMERA_ROOT'])").replace("'sand.npz','sand-input.json'","ds+'.npz',ds+'-input.json'")
            z.writestr(ds+'/prepare_sand.py',prep)
            z.write((cal if ds=='city' else night)/('stage_'+ds+'.zip'),ds+'/stage.zip')
    for file in main.namelist():
        data=main.read(file)
        if file=='hook.py':
            h=data.decode()
            if stereo:h=h.replace('    from tools.native_joint import online_runtime','    apply_camera_offset()\n    from tools.native_joint import online_runtime')+'\n'+(night/'camera_offset.py').read_text()
            else:h=h.replace('assert session.right and not session.pace','assert not session.right and not session.pace')
            data=h.encode()
        if file=='runner.py':
            a=data.decode()
            part=prev[prev.index("    old=r/"):prev.index("    out=tmp")]
            part=part.replace("    c=load(old/", "    spec.update(profile_name='balanced-'+mode[6:],pace=False,capture=False)\n    c=load(old/")
            a=a[:a.index('    old=r/')]+part+a[a.index('    out=tmp'):]
            a=a[:a.index("if __name__==")]+prev[prev.index("if __name__=="):]
            a=a.replace("def left():return int(float((dst.parent/'deadline')","def left():return int(float((dst.parent.parent/'deadline')")
            a=a.replace("dir=dst,prefix='registered-'","dir=os.environ['TEMP_SCENE'],prefix='registered-'")
            a=a.replace("identity=dict(job=job,variant=mode,config=spec,hook=","identity=dict(job=job,variant=mode,config=spec,input=load(dst/(ds+'-input.json')),hook=")
            if stereo:a=a.replace("        assert 'INSTALLED '","        assert 'APPLY_M3ED_OFFSET_1.5' in log.read_text()\n        assert 'INSTALLED '")
            data=a.encode()
        if file=='jobs.json':
            labels=['singleturn-check','singlevelocity','singleobserver']
            data=json.dumps([[ds,x] for x in labels[i%3:]+labels[:i%3]]).encode()
        if file in ('hook.py','runner.py'):compile(data,file,'exec')
        z.writestr(ds+'/'+file,data)
