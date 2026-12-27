from pathlib import Path
src=Path(__file__).absolute().parent
repo=src.parents[3]/'vio-track-influence'/'tools'/'track_influence'
p=repo/'shared_hook.py'
s=p.read_text().replace('    def __init__(self):','''    def __init__(self, reference="start"):
        if reference not in ("start", "end"):
            raise ValueError("Reference must be start or end")
        self.reference=reference''')
s=s.replace('            R = (','''            # With an endpoint reference both orientations already exist
            # when the displacement arrives, even after a stalled interval.
            u,v=(a,b) if self.reference=="end" else (self.previous_a,self.previous_b)
            R = (''').replace('Rotation.from_quat(self.previous_a[4:])','Rotation.from_quat(u[4:])').replace('Rotation.from_quat(self.previous_b[4:])','Rotation.from_quat(v[4:])')
s=s.replace('def attach_pair(cb, folder):','def attach_pair(cb, folder, reference):').replace('combiner = Integrator()','combiner = Integrator(reference)').replace('def install(mode="shared"):','def install(mode="shared", reference="start"):').replace('attach_pair(self, folder)','attach_pair(self, folder, reference)').replace('"secondary": st,','"reference":reference,"secondary": st,')
s=s.replace('    assert mode in ("shared", "sharedpixel")','    if mode not in ("shared", "sharedpixel") or reference not in ("start","end"):\n        raise ValueError("Unsupported dual-solution configuration")')
p.write_text(s)
p=repo/'test_shared_hook.py'
p.write_text(p.read_text()+'''

def test_updated_attitude_applies_to_step_being_emitted():
    a=np.array([0.,0.,0.,0.,0.,0.,0.,1.])
    b=a.copy()
    b[0]=1.
    b[1]=1.
    c=a.copy()
    c[0]=1.
    c[4:]=Rotation.from_euler("z",90,degrees=True).as_quat()
    out=Integrator("end")
    out.push(a,a)
    np.testing.assert_allclose(out.push(c,b)[1:4],[0.,1.,0.],atol=1.e-12)
    with pytest.raises(ValueError):
        Integrator("invalid")
''')
p=Path('endpoint.py')
p.write_text(p.read_text().replace('def endpoint(A,B):','from tools.track_influence.shared_hook import Integrator\n\ndef endpoint(A,B):').replace('    return y','''    model=Integrator("end")
    actual=np.stack([model.push(a,b) for a,b in zip(A,B)])
    np.testing.assert_allclose(actual,y,rtol=0,atol=2e-10)
    return actual'''))
for k in ('verify','package'):
 p=Path(k+'.py');p.write_text(p.read_text().replace("'mix.csv','summary.csv'","'endpoint.csv','path.csv','mix.csv','summary.csv'").replace("'analyze','mix'","'analyze','path_check','endpoint','mix'").replace("'conditional_hook','test_conditional_step'","'conditional_hook','test_conditional_step','shared_hook','test_shared_hook'"))
p=Path('reproduce.py');p.write_text(p.read_text().replace('mix.run()','mix.run()\nimport path_check,endpoint\npath_check.run()\nendpoint.run()'))
