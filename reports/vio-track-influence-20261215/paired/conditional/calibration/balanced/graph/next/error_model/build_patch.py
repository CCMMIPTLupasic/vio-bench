from pathlib import Path
import difflib,sys
patch=[]
out=Path('tools/native_joint')
paths=[out/p for p in ['streaming.py','run_online.py','ONLINE.md','turn_check.py','test_turn_check.py']]
for p in paths:
    old=Path('..')/p
    patch.append(f'diff --git a/{p} b/{p}\n')
    if not old.exists():patch.append('new file mode 100644\n')
    patch.extend(difflib.unified_diff(old.read_text().splitlines(True) if old.exists() else [],p.read_text().splitlines(True),'a/'+str(p) if old.exists() else '/dev/null','b/'+str(p)))
Path('balanced-turn-check.patch').write_text(''.join(patch))
