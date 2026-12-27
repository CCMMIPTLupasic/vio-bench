from pathlib import Path
src=Path('shared.py').read_text().replace("if mode=='shared':","if mode!='sharedpixel':").replace("('shared','sharedpixel')","('shared','sharedpixel','sharedperm0','sharedperm1')")
src=src.replace('            other.membership=other.membership*reliability(other,other.o.covariance_px2,ids,inv)','''            trust=reliability(other,other.o.covariance_px2,ids,inv)
            if mode.startswith('sharedperm'):
                trust=reassign(other,ids,inv,trust,int(mode[-1]))
            other.membership=other.membership*trust''')
src+='\n'+Path('placebo.py').read_text().split('def controls')[0]+'\n'+Path('reassign.py').read_text()
Path('dual_controls.py').write_text(src)
exec(Path('dual_bundle.py').read_text().replace("Path('shared.py')","Path('dual_controls.py')"))
