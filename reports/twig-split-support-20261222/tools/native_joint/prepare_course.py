"""Enable the experimental course factor on a copy of the pinned, prepared runtime."""
from pathlib import Path
import hashlib
import shutil


def patch(folder):
    folder = Path(folder)
    path = folder / 'gyro_bias_ba.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'e5d990344d0b49c6b2eda224a1b9d4f61ed3fcf218917ad181c108e7aa3d4882':
        raise ValueError("Expected the pinned gyro_bias_ba.py")
    src = path.read_text()
    edits = [
        ('        self.out=Path(out)', '''        from course_factor import CourseFactor
        import os
        if self.mode != 'estimate':
            raise ValueError('Course factor requires estimated bias')
        self.course = CourseFactor(os.environ['VIO_COURSE_PATH'])
        self.out=Path(out)'''),
        ('        self.prior_variance=variance', '''        prior, variance = self.course.prior(times[-1], self.bias0, variance)
        self.prior_variance=variance'''),
        ('(self.bias-self.bias0)/variance','(self.bias-prior)/variance'),
        ('        if estimate:\n            bb=', '''        course_cost = self.course.add(H, rhs, damping, times, Tcw, fixedp)
        if estimate:
            bb='''),
        ('float(visual_cost(alpha)+sum', 'float(visual_cost(alpha)+course_cost(alpha,dx)+sum'),
        ('(bias-self.bias0)**2','(bias-prior)**2'),
        ('prior_mean=self.bias0.tolist()', 'prior_mean=prior.tolist(),course=getattr(self.course,"last",None)'),
        ('self.steps+=1;', '''self.summary.update(bias_prior='Current motion estimate after activation, startup prior before',pose_measurements_used=True)
        self.steps+=1;'''),
    ]
    for old, new in edits:
        if src.count(old) != 1:
            raise ValueError(old)
        src = src.replace(old, new)
    src = src.replace('startup bias prior','bias prior + window course regularizer')
    compile(src, str(path), 'exec')
    shutil.copyfile(Path(__file__).with_name('course_factor.py'), folder/'course_factor.py')
    path.write_text(src)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Directory of a disposable copy of gyro_bias_ba.py")
    patch(parser.parse_args().folder)
