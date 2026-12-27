from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
for name,large in [('TWIG-localmap-code.zip',False),('TWIG-localmap.zip',True)]:
    with ZipFile(name,'w')as z:
        for pat in ['*.py','README.md','*.pdf','*.json','*.csv','example/*','inputs/*.npz','scores/*.csv','orb/*.csv','short/*.csv','heading/*.csv']+(['maps/*.npz','short/*.npz','orb/*.npz']if large else []):
            for f in sorted(Path('.').glob(pat)):
                z.write(f,f,compress_type=ZIP_STORED if f.suffix=='.npz' else ZIP_DEFLATED)
    with ZipFile(name)as z:
        assert z.testzip() is None
        print(name,len(z.namelist()),Path(name).stat().st_size)
