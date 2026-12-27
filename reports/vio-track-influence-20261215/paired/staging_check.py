from pathlib import Path
r=Path.home()/'vb/twig-ablation-20261215'
print((r/'right.log').read_text()[-90:])
print('Staged files remain:', Path((r/'ramdir').read_text()).exists())
