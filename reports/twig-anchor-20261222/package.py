import os,hashlib,zipfile
from pathlib import Path
def main():
    old=Path(os.environ['FUS'])/'TWIG-fusion.zip'
    with zipfile.ZipFile('TWIG-anchors.zip','w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
        sums=[]
        def add(d,name):
            z.writestr(name,d,compress_type=zipfile.ZIP_STORED if name.endswith(('.npz','.png'))else zipfile.ZIP_DEFLATED)
            sums.append(hashlib.sha256(d).hexdigest()+'  '+name)
        with zipfile.ZipFile(old) as dep:
            for f in dep.namelist():
                assert not f.startswith('/') and '..' not in f.split('/')
                add(dep.read(f),'fusion/'+f)
        for mask in ['*.py','*.csv','sparse/*.npz','runs/*.csv','runs/*.npz','extra/*.npz','README.md','TWIG-anchors.pdf','setup.sh','reproduce.log','validate.log']:
            for f in sorted(Path('.').glob(mask)):add(f.read_bytes(),str(f))
        z.writestr('SHA256SUMS',chr(10).join(sums)+chr(10))
if __name__=='__main__':main()
