import importlib.abc
import importlib.util
import runpy
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
runtime = Path('/home/andreyostanin/vb/joint-native-packet-20261212/runtime')
sys.path.insert(0, str(runtime))
files = {'main.leapvo': 'scheduled.py', 'gyro_bias_ba': 'cached_gyro.py', 'rgbd_inputs': 'parallel_rgbd.py'}


class FastModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in files:
            return importlib.util.spec_from_file_location(fullname, here/files[fullname])


sys.meta_path.insert(0, FastModules())
runpy.run_path(str(here/"shared.py"), run_name="__main__")
