from pathlib import Path
import difflib,os
root=Path(os.environ['REPO'])
d='tools/native_joint/'
def diff(fn,s):
    p=root/d/fn
    before=p.read_text() if p.exists() else ''
    return ''.join(difflib.unified_diff(before.splitlines(True),s.splitlines(True),fromfile='a/'+d+fn if p.exists()else '/dev/null',tofile='b/'+d+fn))
p=Path(os.environ['BASE'])/'tools/native_joint/revision_model.py'
out=diff('revision_model.py',p.read_text())
out+=diff('gate.py',Path('gate.py').read_text())
out+=diff('cycle_adapter.py',Path('adapter.py').read_text().replace('if __package__:\n    from .gate import CycleGate,preserve_links\nelse:\n    from gate import CycleGate,preserve_links','from .gate import CycleGate,preserve_links'))
text=(root/d/'sparse_frontend.py').read_text()
assert text.strip().endswith('model._measurements = MethodType(measurements, model)')
out+=diff('sparse_frontend.py',text+'''    import os
    mode = os.environ.get("TWIG_RESEARCH_KLT", "")
    if mode:
        from .cycle_adapter import install as install_cycle
        install_cycle(slam, mode)
''')
Path('TWIG-KLT-transfer.patch').write_text(out)
