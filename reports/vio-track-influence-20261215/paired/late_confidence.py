"""Activate the same raw CoTracker3 confidence capture in the M3ED legacy wrapper."""
import zipfile,json
with zipfile.ZipFile("jobs.zip") as src,zipfile.ZipFile("retry.zip","w",zipfile.ZIP_DEFLATED) as out:
 for f in src.namelist():
  body=src.read(f)
  if f=='jobs.json':body=json.dumps([['m3ed','ct3']]).encode()
  if f=='hook.py':
   s=body.decode().replace('    original=sparse_frontend.install','''    from tools.native_joint import run_online
    render=run_online.instrument
    def instrument(text,late=False):
        assert late and mode=='ct3'
        keys=['        frontend_identity = install_tracker(LV, a, torch)',
              '        install_queries(slam, a, LV, torch, frontend_identity)']
        assert all(text.count(k)==1 for k in keys)
        text=text.replace(keys[0],"        a.record_track_confidence=True\\n"+keys[0])
        text=text.replace(keys[1],keys[1]+"\\n        from confidence_depth import configure_slam\\n        configure_slam(slam,a)")
        return render(text,late=late)
    run_online.instrument=instrument
    original=sparse_frontend.install''')
   compile(s,f,'exec')
   body=s.encode()
  out.writestr(f,body)
