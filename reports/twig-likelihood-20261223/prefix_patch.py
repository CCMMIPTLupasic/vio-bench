from pathlib import Path
src=Path('../twig-fresh-support-20261223/graph/metric/varying/past/observer_check.py')
s=src.read_text().replace('src = HERE.parents[4] / "twig-structure-20261223" / "observer"','src = HERE\nfrom signals import integrate,Rotation,estimate')
s=s.replace('        a["obs"] = {','''        keys=z['keys']
        cuts=z['cuts']
        raw=z['obs']
        end=cuts[(keys+2<n).sum()]
        o=raw[:end].astype(float)
        starts=np.repeat(keys,np.diff(cuts))[:end]
        t=a['native'][:,0]
        st=a['stamps']
        ok=(t[starts]>=st[0])&(t[starts+2]<=st[-1]+.04)
        base=starts[ok].min()
        rot=integrate(t[base:starts[ok].max()+3],st,a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
        sig=np.zeros((len(o),6),np.float32)
        sig[ok]=estimate(o[ok],starts[ok]+o[ok,0].astype(int)-base,starts[ok]+o[ok,1].astype(int)-base,a['K'],rot,(640,400))
        a["obs"] = {''').replace('z["obs"][l:r].astype(float)', 'np.c_[o[l:r],sig[l:r]]').replace('stream.joint.variant = "base"','''with np.load("models/m3ed.npz") as tab:
                assert 'm3ed' not in tab['train']
                stream.joint.likelihood=('centre',tab['centre'])''').replace('np.load(HERE.parent / "inputs/twig.npz")["live"]','np.load(HERE / "ct/m3ed-centre.npz")["path"]')
Path('prefix.py').write_text(s)
