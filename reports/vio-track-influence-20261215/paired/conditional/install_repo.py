from pathlib import Path
src=Path(__file__).absolute().parent
repo=src.parents[3]/'vio-track-influence'/'tools'/'track_influence'
p=Path('pose_pass.py').read_text()+'\n'+Path('bounded.py').read_text().split('import numpy as np')[1]
p=p.replace('class HeadCorrection:', '''class HeadCorrection:
    """Relative camera-centre corrections inside a single graph linearization.

    The first batch defines the stream origin. At every next two-frame publication
    use the common window reference. The caller handles any unpaired last frame
    by holding the last world displacement.
    """''')
p=p.replace("        if self.start is None:",'''        if (delta.ndim != 2 or delta.shape[1] != 3 or not np.isfinite(delta).all()
            or first < 0 or first > last or last!=n-1 or len(delta)>n):
            raise ValueError("Invalid publication or camera offsets")
        if self.start is None:''')
p=p.replace('        if last!=n-1 or last-first!=1','        if first<=self.start or last-first!=1')
(repo/'conditional_step.py').write_text(p)
p=Path('test_pose_pass.py').read_text().replace('from pose_pass import','from .conditional_step import HeadCorrection,')
p+='''
def test_rebase_at_window_border():
    adjust=HeadCorrection()
    d=np.arange(45.).reshape(15,3)
    np.testing.assert_array_equal(adjust.step(d,35,34,34,8),np.zeros((1,3)))
    np.testing.assert_array_equal(adjust.step(d,37,35,36,8),d[-2:]-d[-3])
    np.testing.assert_array_equal(adjust.step(d+1000,45,43,44,8),d[-2:]-d[-9])
    np.testing.assert_array_equal(adjust.step(-d,47,45,46,8),-d[-2:]+d[-9])
    np.testing.assert_array_equal(adjust.step(d,48,47,47,8),-d[-1:]+d[-9])

def test_reject_short_graph():
    import pytest
    adjust=HeadCorrection()
    d=np.zeros((8,3))
    adjust.step(d,35,34,34,8)
    with pytest.raises(ValueError):
        adjust.step(d,37,35,36,8)
'''
(repo/'test_conditional_step.py').write_text(p)
p=Path('live_hook.py').read_text().replace('from pose_pass import','from .conditional_step import').replace('def install(mode):','def install(mode="bounded"):')
p=p.replace('    target=Path(os.environ[\'ONLINE_TMP\'])','')
p=p.replace('    assert mode in (\'bounded\',\'boundedunit\',\'boundedpixel\')', '''    """Install once before session construction in the December Balanced runtime.

    Use a separate process for each variant. Nothing is patched on import.
    The main BA keeps motion membership and disables revision covariance.
    """
    if mode not in ('bounded','boundedunit','boundedpixel'):
        raise ValueError('Unknown conditional step')
    if getattr(install, "installed", False):
        raise RuntimeError("Start a fresh process for another variant")''')
p+='    install.installed=True\n'
p=p.replace('    from .conditional_step import HeadCorrection\n','').replace('import normal_blocks,solve,reliability,apply_time_deltas','import normal_blocks,solve,reliability,HeadCorrection')
a=p.index('    trust=reliability')
b=p.index('    R=SE3',a)
p=p[:a]+'''    if mode=='unit-schur':
        branch.data_version=branch.buffer.version
    else:
        branch.o=dataclasses.replace(model.o,covariance_px2=cov)
        branch.data_version=-1
    rows=branch.rows(poses,patches,K,r,*jac,v)
    if mode=='pooled-schur':
        trust=reliability(model,cov,ids,inv)
        rows=(*rows[:-1],rows[-1]*trust[None,:,None,None])
    blocks=normal_blocks(rows,model.ii-fixed,model.jj-fixed,inv,n-fixed,len(ids),birth,model.birth_prior-d)
    matrices={mode:blocks['schur']}
'''+p[b:]
(repo/'conditional_hook.py').write_text(p)
