"""Re-read Tree Tunnel from the first graph pose at 4.08 seconds."""
from holdout_fetch import *
import inspect
additional.update(m3ed='car_forest_tree_tunnel')
src=inspect.getsource(get_more).replace('lo=max(0,(len(full)-901)//2)','lo=34').replace('lo+901','lo+993')
exec(src,globals())
if __name__=='__main__':get_more('m3ed')
