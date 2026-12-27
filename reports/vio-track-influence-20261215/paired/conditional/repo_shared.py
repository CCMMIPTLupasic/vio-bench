from pathlib import Path
src=Path(__file__).absolute().parent
repo=src.parents[3]/'vio-track-influence'/'tools'/'track_influence'
p=Path('shared.py').read_text().replace('from pose_pass import reliability','from .conditional_step import reliability')
p=p.replace("def install(mode):",'''def install(mode="shared"):
    """Register both solutions in a fresh December Balanced worker.

    sharedpixel disables track-level pooling in the second solution.
    The matched permutation controls are archived separately.
    """
    if getattr(install, "installed", False):
        raise RuntimeError("Start a fresh process for another variant")''')
p+='    install.installed=True\n'
(repo/'shared_hook.py').write_text(p)
p=Path('test_shared.py').read_text().replace('from shared import Integrator','from .shared_hook import Integrator').replace('from analyze import CASES','').replace('from tools.track_influence.conditional import combine','from .conditional import combine').replace('from bounded import HeadCorrection','').replace('from tools.track_influence.conditional_step import HeadCorrection as RepoCorrection','').split('def test_shift_independent')[0]
(repo/'test_shared_hook.py').write_text(p)
