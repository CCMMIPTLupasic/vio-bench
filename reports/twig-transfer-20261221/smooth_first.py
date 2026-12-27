"""Causal alternative to consensus between instantaneous increments."""
from pathlib import Path
src=Path('robust_turn.py').read_text()
def change(old,new):
    global src
    assert old in src
    src=src.replace(old,new,1)
change('*, rate_correction):','''*, rate_correction, mode):
        self.mode = mode
        self.ma = self.mb = 0.
        self.prev_signal = None''')
change('self.rate = self.diff = self.speed = 0.0','''self.rate = self.diff = self.speed = 0.0
                self.ma = self.mb = 0.
                self.prev_signal = None''')
change('                change = 0.0','''                change = graph_yaw = klt_yaw = 0.0''')
change('                beta = np.exp(-dt / 1.0)','''                obs = (graph_yaw, klt_yaw, dt) if klt is not None else None
                if self.mode == "pair" and obs is not None and self.prev_signal is not None:
                    g, v, duration = self.prev_signal
                    x, y = graph_yaw + g, klt_yaw + v
                    change = np.median([0.,x,y]) * dt/(dt + duration)
                self.prev_signal = obs
                beta = np.exp(-dt / 1.0)
                self.ma = beta*self.ma + (1.-beta)*graph_yaw/dt
                self.mb = beta*self.mb + (1.-beta)*klt_yaw/dt''')
change('                residual = self.diff - baseline','''                visual = np.median([0.,self.ma,self.mb]) if self.mode == "ewma" else self.diff
                residual = visual - baseline''')
Path('smooth_turn.py').write_text(src)
