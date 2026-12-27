from pathlib import Path
import os,hashlib,zipfile,difflib
root=Path(os.environ['ROOT']);src=root/'tools/native_joint'
def patch():
    diff=''
    for f in ('streaming.py','run_online.py','online_runtime.py','disparity_bias.py','test_disparity_bias.py','DISPARITY_BIAS.md'):
        before=Path('original')/f
        p='tools/native_joint/'+f
        diff+=''.join(difflib.unified_diff(before.read_text().splitlines(True) if before.exists()else [],(src/f).read_text().splitlines(True),'a/'+p if before.exists() else '/dev/null','b/'+p))
    Path('TWIG-stereo.patch').write_text(diff)
def create():
    patch()
    with zipfile.ZipFile('TWIG-rural.zip','w',zipfile.ZIP_DEFLATED)as z:
        sig=[]
        def add(f,name):
            data=f.read_bytes();sig.append(hashlib.sha256(data).hexdigest()+'  '+name)
            z.writestr(name,data,compress_type=zipfile.ZIP_STORED if name.endswith('.npz') else zipfile.ZIP_DEFLATED)
        for mask in ['ct/*.npz','ct/*.csv','*pdf','*.patch','transfer.csv','README.md','tests.log','ape_metric.py','injected_ct.py','validate_ct.py','summarize_ct.py','report_rural.py','verify_bias.py','requirements.txt']:
            for f in Path('.').glob(mask):add(f,str(f))
        for f in src.glob('*.py'):
            if not f.name.startswith('test_') or f.stem in ('test_disparity_bias','test_packet_scale'):add(f,'tools/native_joint/'+f.name)
        add(src/'DISPARITY_BIAS.md','tools/native_joint/DISPARITY_BIAS.md')
        for n in ('m3ed','summer','winter','rosario'):
            for d in ['records/'+n+'.npz','frozen/'+n+'-main-observer.npz']:
                add(Path('../twig-ablation-20261219/data')/d,'data/'+d)
        z.writestr('SHA256SUMS',chr(10).join(sig)+chr(10))
if __name__=='__main__':create()
