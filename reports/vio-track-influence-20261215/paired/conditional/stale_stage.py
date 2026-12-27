from pathlib import Path
r=Path.home()/'vb/twig-ablation-20261215/power-right'
assert "FileExistsError" in (r/'right.log').read_text()
assert not Path((r/'ramdir').read_text()).exists()
(r/'winter.ready').rename(r/'winter.failed')
(r/'release').touch()
