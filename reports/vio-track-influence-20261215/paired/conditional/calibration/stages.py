def packet_bias(supplier,fb):
    from tools.native_joint.live_packets import LivePackets
    import numpy as np
    # Freeze b on the main thread at the first processing of k. Both FIFO entries see identical data.
    prepare=LivePackets.precompute
    submit=LivePackets.submit
    def adjust(self,k,frame):
        if getattr(self,'_cal_frame',None)!=k:
            self._cal_frame=k
            self._cal_b=float(supplier())
        image,rho,p=frame
        return image,np.where(p>0,rho+np.float32(self._cal_b/fb),0.).astype(np.float32),p
    def pre(self,k,frame):
        return prepare(self,k,adjust(self,k,frame))
    def send(self,k,frame,*a,**kw):
        return submit(self,k,adjust(self,k,frame),*a,**kw)
    LivePackets.precompute=pre
    LivePackets.submit=send

def shift_pair(dx=0.,dy=0.,yaw=0.):
    import cv2,numpy as np
    from tools.native_joint import stereo_input
    matcher=stereo_input.matcher
    class Matcher:
        def __init__(self,settings): self.base=matcher(settings)
        def compute(self,L,R):
            h,w=L.shape
            # positive dx shifts the right image to the left, so observed disparity increases.
            A=np.array([[1.,0.,-dx],[0.,1.,-dy]],float)
            V=cv2.warpAffine(R,A,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
            return self.base.compute(L,V)
    stereo_input.matcher=Matcher
