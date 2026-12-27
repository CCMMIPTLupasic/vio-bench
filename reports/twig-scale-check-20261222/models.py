from trials import *
import free_motion
import anchor_scale as ac
class Motion(Trial):
    def common(self,K):
        if self.mode.endswith('_old'):return AnchorScale.common(self,K)
        return super().common(K)
    def step(self,*args):
        kind=self.mode.split('_')[0]
        if kind not in ['free','parallel','two','gain']:return super().step(*args)
        def solve(*pars,variance,fb,sigma):
            return free_motion.fit(*pars,variance,fb,kind)
        with patch.object(ac,'solve',solve):
            return super().step(*args)
