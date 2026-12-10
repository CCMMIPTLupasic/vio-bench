"""Explicit execution device; constructing this is forbidden in plan/preflight."""
import re,time


def parse_device(value):
    if value=='cuda':return 'cuda:0'
    if value!='cpu' and not re.fullmatch(r'cuda:[0-9]+',value):raise ValueError('Device must be cpu or cuda:N')
    return value


class DeviceRun:
    def __init__(self,torch,device,limit_mib):
        self.torch=torch;self.device=torch.device(parse_device(device));self.info=dict(device=str(self.device),GPU_jobs=0)
        if self.device.type=='cuda':
            if not torch.cuda.is_available():raise RuntimeError('Requested CUDA is unavailable; refusing CPU fallback')
            torch.cuda.set_device(self.device)
            props=torch.cuda.get_device_properties(self.device)
            self.info.update(gpu=props.name,total_memory_bytes=props.total_memory)
            if limit_mib is not None:
                fraction=limit_mib*1024**2/props.total_memory
                if not 0<fraction<=1:raise ValueError('CUDA memory limit exceeds device memory')
                torch.cuda.set_per_process_memory_fraction(fraction,self.device)
                self.info['cuda_allocator_limit_mib']=limit_mib
            self.info['GPU_jobs']=1

    def start(self):
        if self.device.type=='cuda':
            self.torch.cuda.synchronize(self.device);self.torch.cuda.reset_peak_memory_stats(self.device)
        self.t0=time.perf_counter()

    def stop(self):
        if self.device.type=='cuda':
            self.torch.cuda.synchronize(self.device)
            self.info.update(peak_allocated_bytes=self.torch.cuda.max_memory_allocated(self.device),
                             peak_reserved_bytes=self.torch.cuda.max_memory_reserved(self.device))
        return dict(self.info,tracker_wall_s=time.perf_counter()-self.t0)
