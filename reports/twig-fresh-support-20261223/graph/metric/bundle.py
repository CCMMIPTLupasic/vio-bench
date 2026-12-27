from metric import *
from zipfile import ZipFile,ZIP_DEFLATED
def bundle():
    def put(p):
        z.write(p,p.relative_to(ROOT.parent))
    with ZipFile(HERE/'TWIG-metric.zip','w',ZIP_DEFLATED,compresslevel=2)as z:
        for pattern in ['*.py','*.csv','*.md','*.pdf','new*/*.npz','new*/*/*.npz']:
            for p in HERE.glob(pattern):put(p)
        for f in ['probe.py','graph/replay.py','graph/support.py']:put(HERE.parents[1]/f)
        for f in ['requirements.txt','curves.csv','tools/native_joint/motion_bias.py','tools/native_joint/__init__.py']:put(ROOT/f)
        for name in 'local spatial shared experiment common uncertain stats ape_metric graph measure distribution bridge axes'.split():put(ROOT/(name+'.py'))
        for s in set(s for s,n in cases()):put(ROOT/s/'clips.txt')
        for s,n in cases():
            for d in ['inputs','calc','repeat']:put(ROOT/s/d/(n+'.npz'))
            put(EXT/s/'samples'/(n+'.npz'))
            put(HERE.parent/'controls'/f'{s}-{n}-same_weight.npz')
        put(EXT/'observer/ape_metric.py')
        for p in ['m3ed']+['klt-'+n for n in sorted(set(n for s,n in cases()))]:
            src=EXT/'observer/data'/(p+'.npz')
            import io
            with np.load(src)as dat:
                buf=io.BytesIO()
                keys=['T','live','gt','lever'] if p=='m3ed' else ['stamps','rates','acc']
                np.savez_compressed(buf,**{k:dat[k] for k in keys})
                z.writestr(str(src.relative_to(ROOT.parent)),buf.getvalue())
if __name__=='__main__':bundle()
