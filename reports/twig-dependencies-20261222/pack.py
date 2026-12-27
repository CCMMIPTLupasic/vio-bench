from pathlib import Path
import zipfile,hashlib,os
def main():
    out='TWIG-dependencies.zip'
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=2)as z:
        sums=[]
        def add(d,name):
            z.writestr(name,d,compress_type=zipfile.ZIP_STORED if name.endswith(('.npz','.png'))else zipfile.ZIP_DEFLATED)
            sums.append(hashlib.sha256(d).hexdigest()+'  '+name)
        keys='*.py *.csv README.md requirements.txt viewer.tpl verify.cjs TWIG-clouds.html TWIG-dependencies.pdf Tree-Tunnel.png series/*.npz depth/*.npz depth/*.npy matched/*.npz matched/*.csv sweep/*.npz sweep/*.csv refs/*.npz apecache/*.npz apecache/*.npy'.split()
        for f in sorted(set(f for k in keys for f in Path('.').glob(k))):
            if f.name not in ('sweep.py','pack.py','testpack.py'):add(f.read_bytes(),str(f))
        for name in ['inputs.py','transfer_klt.py','series.py','likelihood.py','middle.py']:
            add((Path(os.environ['PREV'])/name).read_bytes(),'previous/'+name)
        with zipfile.ZipFile(Path(os.environ['TWIG_FACTORS'])/'TWIG-factors-replay.zip')as old:
            for name in old.namelist():
                assert not name.startswith('/') and '..' not in name.split('/')
                add(old.read(name),'factors/'+name)
        z.writestr('SHA256SUMS','\n'.join(sums)+'\n')
if __name__=='__main__':main()
