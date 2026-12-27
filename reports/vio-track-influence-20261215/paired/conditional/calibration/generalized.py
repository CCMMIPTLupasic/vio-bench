from pathlib import Path
p=Path('metric_offset.py')
s=p.read_text()
s=s.replace('min_points=20, iters=7','min_points=20, iters=7, model="stereo", z_floor=.00618, z_quad=.00330')
s=s.replace('    if len(A)<min_points:return None','''    if model not in ("stereo","z","inverse"):raise ValueError("Invalid depth model")
    if len(A)<min_points:return None''')
s=s.replace('    if np.ptp(np.percentile(d,[15,85]))<1.:return None','''    # For RGB-D the input `disparity` is measured inverse Z (1/m). Optimize in
    # dimensionless steps of 10 cm or 0.01 inverse metres and return SI units.
    unit={"stereo":1.,"inverse":.01,"z":.10}[model]
    if model!="stereo":
        metres=1./d
        noise=100.*np.hypot(z_floor*d*d,z_quad)
        d=100.*d
    if np.ptp(np.percentile(d,[15,85]))<1.:return None''')
s=s.replace('        D=M*(d+b)[:,None,None]\n        r=z+u*(d+b)[:,None]','''        if model=="z":
            if np.min(metres+b*unit)<=.10:return None
            corrected=100./(metres+b*unit)
            derivative=-unit*corrected**2/100.
            u_b=u*derivative[:,None]
        else:
            corrected=d+b
            u_b=u
        D=M*corrected[:,None,None]
        r=z+u*corrected[:,None]''')
s=s.replace('L,u[:,:,None]','L,u_b[:,:,None]').replace('[D,u[:,:,None]','[D,u_b[:,:,None]')
s=s.replace('return float(b),float(info)','return float(b*unit),float(info/unit**2)')
p.write_text(s)
