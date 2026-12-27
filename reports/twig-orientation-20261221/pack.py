from pathlib import Path
import zipfile as z
for full in (False,True):
    name='TWIG-orientation'+(''if full else '-code')+'.zip'
    with z.ZipFile(name,'w')as a:
        for pat in ['*.py','README.md','*.pdf','*.csv','inputs/*','pairs/*']:
            for f in Path('.').glob(pat):
                a.write(f,f,compress_type=z.ZIP_STORED if f.suffix=='.npz' else z.ZIP_DEFLATED)
        if full:
            with z.ZipFile('../twig-prob-20261221/TWIG-probability.zip')as b:
                for s in b.namelist():
                    if s.endswith(('.py','.json','.csv'))or s=='README.md' or (s.split('/')[0] in ('data','inputs','features','result','stats','fits')and s.split('/')[-1].startswith(('m3ed','ponds','sand','city'))):
                        a.writestr('upstream/'+s,b.read(s),compress_type=z.ZIP_STORED if s.endswith('.npz') else z.ZIP_DEFLATED)
    with z.ZipFile(name)as f:
        assert f.testzip() is None
        print(name,len(f.namelist()),Path(name).stat().st_size)
