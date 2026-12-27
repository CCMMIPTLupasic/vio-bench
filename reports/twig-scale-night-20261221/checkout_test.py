"""Re-run the release replay against the isolated checkout patch with continuity disabled."""
from pathlib import Path
import sys,inspect
checkout_root=Path(__file__).resolve().parent
sys.path.insert(0,str(checkout_root/'checkout'))
import tools.native_joint
from inputs import *
from tools.native_joint import streaming,metric_stereo,velocity_window as vw
from experiment_offset import patch,save,score
from bounded import get_cues
assert str(checkout_root/'checkout') in streaming.__file__
raw=inspect.getsource(e.stream)
env=vars(e)
raw=raw.replace('*,flush=False','*,evidence=None,flush=False')
exec(raw,env)
source=(checkout_root/'release_test.py').read_text()
exec(source[source.index('def trial('):source.index('if __name__')].replace('-release-', '-checkout-'))
rows=[trial(n,.20) for n in cams]
save('checkout-replay.csv',rows)
