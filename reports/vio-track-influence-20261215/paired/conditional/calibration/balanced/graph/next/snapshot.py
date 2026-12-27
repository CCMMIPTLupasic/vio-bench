from pathlib import Path
import shutil,difflib
live=Path('../../../../../../../../vio-bench-m3ed-direction/tools/native_joint')
ref=Path('../tools/native_joint')
dest=Path("tools/native_joint")
dest.mkdir(parents=True,exist_ok=True)
Path("tools/__init__.py").write_text('')
patch=[]
for k in sorted([q.name for q in ref.iterdir() if q.suffix in ('.md','.py')]+['turn_gain.py','test_turn_gain.py']):
    if not (live/k).is_file():continue
    shutil.copyfile(live/k,dest/k)
    before=(ref/k).read_text().splitlines(True) if (ref/k).exists() else []
    after=(live/k).read_text().splitlines(True)
    patch.extend(difflib.unified_diff(before,after,fromfile='a/tools/native_joint/'+k if before else '/dev/null',tofile='b/tools/native_joint/'+k))
Path('balanced-turn.patch').write_text(''.join(patch))
