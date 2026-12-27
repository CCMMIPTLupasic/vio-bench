"""Generate and validate the alternative patch for the checkout with ScaleEvidence."""
import release
from pathlib import Path
import tempfile,subprocess,shutil,sys,json,hashlib,os
root=Path(__file__).resolve().parent
checkout=root.parent.parent/'vio-bench-m3ed-direction'
if not (checkout/'tools/native_joint/velocity_window.py').exists():
    checkout=root/'checkout-source'
out=root/'checkout'
def build():
    out.mkdir(exist_ok=True)
    release.snap=checkout;release.target=out
    # Limit the copy to the relevant native joint runtime and its tests.
    local=out/'tools';local.mkdir(exist_ok=True)
    src=checkout/'tools';(local/'native_joint').mkdir(exist_ok=True)
    if (src/'__init__.py').exists():shutil.copyfile(src/'__init__.py',local/'__init__.py')
    for f in (src/'native_joint').glob('*.py'):
        shutil.copyfile(f,local/'native_joint'/f.name)
    for f in ('observer_profile.json','reference-live-late-20261208.zip','reference-runtime-20261211.zip'):
        shutil.copyfile(src/'native_joint'/f,local/'native_joint'/f)
    s=(root/'release.py').read_text()
    old='    normal: np.ndarray'
    # Keep positional compatibility with the optional continuity evidence field.
    assert s.count(old)==2
    s=s.replace(old,'    scale: Optional[ScaleEvidence] = None')
    s=s.replace("TWIG-stereo-guard.patch","TWIG-checkout.patch")
    env={'__file__':str(root/'release.py'),'__name__':'checkout_builder'}
    exec(s,env);env.update(snap=checkout,target=out);env['build']()
    patch=root/'TWIG-checkout.patch'
    print('checking patch on current checkout',flush=True)
    subprocess.run(['git','apply','--check',str(patch)],cwd=checkout,check=True)
    with tempfile.TemporaryDirectory() as tmp:
        base=Path(tmp);subprocess.run(['git','init','-q'],cwd=base,check=True)
        for f in (src/'native_joint').glob('*.py'):
            p=base/'tools/native_joint'/f.name
            p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(f,p)
        subprocess.run(['git','apply',str(patch)],cwd=base,check=True)
        for f in (local/'native_joint').glob('*.py'):
            assert f.read_bytes()==(base/'tools/native_joint'/f.name).read_bytes()
    tests=['velocity_window','streaming','observer_profile','run_online','packet_scale','horizon_scale','joint_packet','scale_reference']
    files=[f'tools/native_joint/test_{x}.py' for x in tests]
    result=subprocess.run([sys.executable,'-B','-m','pytest','-q','-p','no:cacheprovider',*files],cwd=out)
    result.check_returncode()
if __name__=='__main__':build()
