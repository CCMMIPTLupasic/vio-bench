"""Load exactly the controlled upstream of the saved live_late experiment."""
import os,sys,runpy,importlib.abc,importlib.util
from pathlib import Path
H=Path(__file__).resolve().parent
os.environ['CUDA_LAUNCH_BLOCKING']='0'
sys.path.insert(0,str(H));sys.path.insert(0,str(H/'code/methods/leapvo'))
class Controlled(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname=='main.leapvo':return importlib.util.spec_from_file_location(fullname,H/'leapvo-controlled.py')
sys.meta_path.insert(0,Controlled())
sys.argv=[str(H/'late-entry.py'),*sys.argv[1:]]
runpy.run_path(str(H/'late-entry.py'),run_name='__main__')
