from pathlib import Path
import os,hashlib,zipfile
def main():
    root=Path(os.environ['DEP'])
    with zipfile.ZipFile('TWIG-fusion.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2)as z:
        sums=[]
        def add(d,name):
            z.writestr(name,d,compress_type=zipfile.ZIP_STORED if name.endswith(('.npz','.png'))else zipfile.ZIP_DEFLATED)
            sums.append(hashlib.sha256(d).hexdigest()+'  '+name)
        keys='*.py *.csv README.md requirements.txt TWIG-fusion.pdf runs/*.npz runs/*.csv strict/*.csv strict/*.npz early/*.npz extra/*.npz'.split()
        for f in sorted(set(f for k in keys for f in Path('.').glob(k))):
            if f.name not in ('depth_ape.py','sampling.csv','bundle.py','testpack.py') and not f.stem.endswith(('-range20','-stable20')):add(f.read_bytes(),str(f))
        for f in sorted((root/'apecache').glob('*')):
            if f.suffix in ('.npy','.npz'):add(f.read_bytes(),'deps/apecache/'+f.name)
        for f in sorted((root/'sweep').glob('*.npz')):add(f.read_bytes(),'deps/sweep/'+f.name)
        for name in ['inputs.py','transfer_klt.py']:
            add((Path(os.environ['PREV'])/name).read_bytes(),name)
        with zipfile.ZipFile(Path(os.environ['TWIG_FACTORS'])/'TWIG-factors-replay.zip')as old:
            for name in old.namelist():
                assert not name.startswith('/') and '..' not in name.split('/')
                add(old.read(name),'factors/'+name)
        z.writestr('SHA256SUMS','\n'.join(sums)+'\n')
if __name__=='__main__':main()
