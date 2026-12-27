"""One disposable local image directory at a time, outside original dataset roots."""
from pathlib import Path
import tempfile,subprocess,sys,os,zipfile,shutil,time,traceback,json
root=Path(__file__).parent.resolve()
r=root.parent
def run(ds):
    src=root/ds
    deadline=float((r/'deadline').read_text())
    def start(args,cwd,f,limit,env):
        remain=int(deadline-time.time())-180
        if remain<500:raise RuntimeError('deadline')
        with f.open('x') as out:
            subprocess.run(['timeout','-k','5',str(min(remain,limit)),sys.executable,*args],cwd=cwd,env=env,stdout=out,stderr=subprocess.STDOUT,check=True)
    env=dict(os.environ)
    assert shutil.disk_usage(root).free>2050*2**20
    with tempfile.TemporaryDirectory(dir=root,prefix='tmp-'+ds+'-') as name:
        work=Path(name)
        if (src/'stage.zip').exists():
            location=work/('m3ed-'+ds)
            location.mkdir()
            with zipfile.ZipFile(src/'stage.zip') as z:
                assert set(z.namelist())=={'sand.py','ranges.py','stereo_rect.py'}
                z.extractall(location)
            stage_env=dict(env,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',PYTHONPATH=str(r.parent/'native-lk-e0b9-20261129/deps'))
            start(['-u','sand.py'],location,src/'stage.log',4800,stage_env)
            assert (location/'ready').is_file()
            check=r.parent/'twig-calibration-20261216'/('m3ed-'+ds)/(ds+'-input.json')
            old,new=[json.loads(p.read_text()) for p in (check,location/(ds+'-input.json'))]
            for k in ['cam_hashes','imu_sha256','gt_sha256','n']:
                assert old[k]==new[k],(ds,k)
            env['CAMERA_ROOT']=str(location)
        env['TEMP_SCENE']=name
        start(['runner.py'],src,src/'runner.log',4300,env)
        states=[json.loads(x.read_text())['status'] for x in src.glob('*/state.json')]
        assert len(states)==len(json.loads((src/'jobs.json').read_text())) and set(states)=={'done'},states
        print(ds,states,flush=True)
while time.time()<float((r/'deadline').read_text())-1800:
    if (root/'stop').exists():raise SystemExit
    if all((r/x/'runner.log').read_text().endswith('finished\n') for x in ['live','live-pace']):break
    time.sleep(20)
for ds in ['grass2','grass1','rough','city','sand','ponds']:
    if (root/'stop').exists() or time.time()>float((r/'deadline').read_text())-1200:break
    try:
        print('start',ds,time.time(),flush=True)
        run(ds)
    except Exception:traceback.print_exc()
print('finished',flush=True)
