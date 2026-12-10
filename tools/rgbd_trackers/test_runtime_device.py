import unittest
from types import SimpleNamespace
import torch
from runtime_device import DeviceRun,parse_device


class DeviceTests(unittest.TestCase):
    def test_device_names_and_cpu_never_probe_cuda(self):
        self.assertEqual(parse_device('cuda'),'cuda:0')
        for value in ['auto','mps','cuda:-1','cuda:abc']:
            with self.assertRaises(ValueError):parse_device(value)
        class NoCUDA:
            def __getattr__(self,name):raise AssertionError('Unexpected CUDA probe: '+name)
        run=DeviceRun(SimpleNamespace(device=torch.device,cuda=NoCUDA()),'cpu',None)
        run.start();info=run.stop();self.assertEqual(info['GPU_jobs'],0);self.assertEqual(info['device'],'cpu')

    def test_cuda_sync_timing_and_memory_cap_are_explicit(self):
        events=[]
        class CUDA:
            def is_available(self):return True
            def set_device(self,d):events.append('device')
            def get_device_properties(self,d):return SimpleNamespace(name='test GPU',total_memory=8*1024**2)
            def set_per_process_memory_fraction(self,f,d):events.append(('fraction',f))
            def synchronize(self,d):events.append('sync')
            def reset_peak_memory_stats(self,d):events.append('reset')
            def max_memory_allocated(self,d):return 123
            def max_memory_reserved(self,d):return 456
        run=DeviceRun(SimpleNamespace(device=torch.device,cuda=CUDA()),'cuda:1',4)
        run.start();info=run.stop()
        self.assertEqual(events,['device',('fraction',.5),'sync','reset','sync'])
        self.assertEqual(info['peak_allocated_bytes'],123);self.assertEqual(info['peak_reserved_bytes'],456)
        self.assertEqual(info['device'],'cuda:1');self.assertEqual(info['GPU_jobs'],1)

    def test_missing_cuda_refuses_cpu_fallback(self):
        fake=SimpleNamespace(device=torch.device,cuda=SimpleNamespace(is_available=lambda:False))
        with self.assertRaisesRegex(RuntimeError,'unavailable'):DeviceRun(fake,'cuda:0',None)


if __name__=='__main__':unittest.main()
