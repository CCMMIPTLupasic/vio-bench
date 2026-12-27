from pathlib import Path
r=Path.home()/'vb/twig-ablation-20261215'
assert all((r/part/'runner.log').read_text().endswith('finished\n') for part in ('r2','r3','r4','r5','r6'))
(r/'release').touch()
print('Released task-specific staged FoMo right images')
