"""Create an isolated candidate and an opt-in patch on the frozen Observer."""
from pathlib import Path
import shutil,difflib,sys
out=Path(__file__).resolve().parent
snap=out.parent/'twig-velocity-20261217/observer'
old=out.parent/'twig-disparity-20261220/candidate'
target=out/'candidate'
def build():
    if not (target/'tools').exists():shutil.copytree(snap/'tools',target/'tools',ignore=shutil.ignore_patterns('__pycache__'))
    rel=Path('tools/native_joint')
    patch=''
    def write(name,s):
        nonlocal patch
        orig=snap/rel/name
        text=orig.read_text() if orig.exists() else ''
        compile(s,name,'exec')
        (target/rel/name).write_text(s)
        patch+=''.join(difflib.unified_diff(text.splitlines(True),s.splitlines(True),fromfile='a/'+str(rel/name) if orig.exists() else '/dev/null',tofile='b/'+str(rel/name)))
    st=(old/rel/'streaming.py').read_text().replace('enable_stereo_scale(self, fb, applied_offset)','enable_metric_guard(self, fb, *, paired=True)').replace('from .stereo_scale import StereoScale','from .stereo_runtime import StereoScale').replace('StereoScale(fb, applied_offset)','StereoScale(fb, paired=paired)')
    assert st.count('enable_metric_guard')==1
    write('streaming.py',st)
    write('velocity_window.py',(old/rel/'velocity_window.py').read_text())
    for name in ('stereo_observer.py','consensus.py','stereo_runtime.py'):
        write(name,(out/name).read_text().replace('from stereo_observer import','from .stereo_observer import'))
    (out/'twig-guard.patch').write_text(patch)
if __name__=='__main__':build()
