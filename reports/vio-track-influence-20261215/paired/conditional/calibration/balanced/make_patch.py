from pathlib import Path
import difflib,hashlib
root=Path('../../../../../../vio-bench-m3ed-direction/tools/native_joint')
patch=[]
hashes=[]
for name in sorted([p.name for p in Path("original").iterdir()]+['horizon_scale.py','test_horizon_scale.py']):
    src=Path("original")/name
    before=src.read_text().splitlines(True) if src.is_file() else []
    after=(root/name).read_text().splitlines(True)
    location='tools/native_joint/'+name
    hashes.append(hashlib.sha256((root/name).read_bytes()).hexdigest()+'  '+location+'\n')
    patch.extend(difflib.unified_diff(before,after,fromfile='a/'+location if before else '/dev/null',tofile='b/'+location))
Path('balanced-horizon.patch').write_text(''.join(patch))
Path('installed.sha256').write_text(''.join(hashes))
