"""Load a private upstream copy with an explicit CUDA blocking setting."""
import importlib.abc
import importlib.util
import os
from pathlib import Path
import runpy
import sys

mode,source,entry=sys.argv[1:4]
args=sys.argv[4:]
assert mode in ('0','1')
os.environ['CUDA_LAUNCH_BLOCKING']=mode
sys.path.insert(0,str(Path(entry).parent))
class ControlledUpstream(importlib.abc.MetaPathFinder):
    def find_spec(self,fullname,path=None,target=None):
        if fullname=='main.leapvo':
            return importlib.util.spec_from_file_location(fullname,source)
        return None

# Let the unchanged entry install its paths and dependency shims first.
sys.meta_path.insert(0,ControlledUpstream())
sys.argv=[entry]+args
runpy.run_path(entry,run_name='__main__')
