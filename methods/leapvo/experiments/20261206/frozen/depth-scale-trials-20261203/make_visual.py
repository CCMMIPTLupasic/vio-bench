"""Generate paired CT3/KLT runners with identical drop-missing-birth factors."""
import hashlib,os
from pathlib import Path
from make_source import make as base_make

def once(text,old,new):
    assert text.count(old)==1,old
    return text.replace(old,new)

def make(source,out,case):
    lk=Path(out).parent.name=='lk'
    os.environ.update(VIO_ONLINE_FAST_DEPTH='1',VIO_ONLINE_CUDNN_AUTOTUNE='0',VIO_ONLINE_DEPTH_GEOMETRY='auto',VIO_ONLINE_FNET_CHUNK='0' if lk else '2',VIO_ONLINE_FNET_CHANNELS_LAST='0',VIO_ONLINE_CT3_RESOLUTION='native',VIO_ONLINE_VRAM_WARMUP_FRAMES='40',VIO_ONLINE_DROP_MISSING_BIRTH='1')
    os.environ.pop('VIO_ONLINE_NATIVE_LK_H5',None)
    proof=base_make(source,out,case)
    s=Path(out).read_text()
    s=once(s,'        online.observe(k,float(t[k]),pair,time.perf_counter()-frame_clock)','        online.observe(k,float(t[k]),pair,time.perf_counter()-frame_clock,initialized=bool(slam.is_initialized))')
    if lk:
        s=once(s,'choices=["leap", "cotracker3", "cached"]','choices=["leap", "cotracker3", "cached", "lk"]')
        s=once(s,'        from frontends import install_tracker, install_queries','        from frontends import install_queries\n        from lk_tracker import install_tracker')
        s=once(s,'    from observer import Observer','    from graph_lk import attach\n    lk_tracker = attach(slam, [int(r[0]) for r in rows])\n    from observer import Observer')
        s=once(s,'        L, invd, prior_gate = load(k)','        L, invd, prior_gate = load(k)\n        lk_tracker.advance(k,L)')
        s=once(s,'    pool.shutdown()','    lk_tracker.close()\n    pool.shutdown()')
    compile(s,str(out),'exec');Path(out).write_text(s)
    proof.update(tracker='LK prepared frame rate' if lk else 'CT3 native chunk2',generated_sha256=hashlib.sha256(Path(out).read_bytes()).hexdigest(),adapter_sha256={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ('graph_lk.py','lk_tracker.py','make_visual.py')})
    return proof
