"""Kill this experiment child if its supervisor dies; no orphan GPU jobs."""
import ctypes,os,signal,sys
parent=os.getppid()
libc=ctypes.CDLL(None,use_errno=True)
if libc.prctl(1,signal.SIGTERM,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_PDEATHSIG')
if os.getppid()!=parent:raise SystemExit('Supervisor already exited')
os.execvpe(sys.argv[1],sys.argv[1:],os.environ)
