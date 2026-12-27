from pathlib import Path
import zipfile,json
r=Path('runner.py').read_text().replace("pace=False,capture=False","pace=True,capture=False").replace("mode[6:]", "mode[6:].removesuffix('-pace')").replace("twig-velocity-20261217","twig-velocity-paced-20261217")
r=r.replace("        count,ape=score(ds,p)", """        count,ape=score(ds,p)
        from tools.native_joint.online_metrics import audit
        with np.load(dst/(ds+'.npz')) as z:
            extra=audit(np.load(out/'arrival.npy'),p,paced=True,preview=np.loadtxt(out/'preview.txt',ndmin=2),gt=z['gt'],lever=z['lever'])
        assert abs(extra['ape_rmse_m']-ape)<1e-7
        shutil.copyfile(out/'preview.txt',target/'preview.txt')
        extra['peak_fifo']=profile['peak_fifo']
        save(target/'timing.json',extra)
        record.update(delay_ms=extra['delay_ms']['p95'],queue_ms=extra['queue_ms']['p95'],preview=extra['preview']['emitted'])
""")
r=r.replace("job['outputs'].append(str(target/'anchor.txt'))","job['outputs']+=[str(target/file) for file in ('anchor.txt','timing.json')]")
r=r.replace("for key in ['poses','matches','APE','fps','peak','reserve','p95_ms']","for key in ['poses','matches','APE','peak','reserve','delay_ms','queue_ms','preview']")
h=Path('hook.py').read_text().replace('and not session.pace','and session.pace').replace("    start=online_runtime.Session.start","    mode=mode.removesuffix('-pace')\n    start=online_runtime.Session.start").replace("print('INSTALLED',mode,","print('INSTALLED',mode+'-pace',")
for body in (h,r):compile(body,'pace','exec')
with zipfile.ZipFile('run.zip') as src,zipfile.ZipFile('pace.zip','w',zipfile.ZIP_DEFLATED) as z:
 for x in src.namelist():
    u=src.read(x)
    if x=='hook.py':u=h.encode()
    if x=='runner.py':u=r.encode()
    if x=='jobs.json':u=json.dumps([[n,'singleobserver-pace'] for n in ('m3ed','winter','summer','rosario','park','garden')]).encode()
    z.writestr(x,u)
