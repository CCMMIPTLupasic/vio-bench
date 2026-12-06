"""Direct birth-rho assignment and persistent neural prior are separate switches."""
import json
from pathlib import Path
import numpy as np
import torch


def intervene(patches,prior,weights,initial,neural,use_initial,use_prior):
 native=~neural;before=patches[native].clone();native_prior=prior[native].clone();native_weight=weights[native].clone()
 if not use_initial:patches[neural]=initial[neural]
 if not use_prior:weights[neural]=0
 assert torch.equal(patches[native],before) and torch.equal(prior[native],native_prior) and torch.equal(weights[native],native_weight)
 expected=prior[neural,None,None].expand_as(patches[neural]) if use_initial else initial[neural]
 assert torch.equal(patches[neural],expected)
 assert bool((weights[neural]>0).all()) if use_prior else bool((weights[neural]==0).all())


class BirthFactorial:
 def __init__(self,out,mode):
  assert mode in ('mono_init','mono_prior','mono_both')
  self.out=Path(out);self.I=mode!='mono_prior';self.P=mode!='mono_init';self.mode=mode
  self.rows=[];self.packets=[];self.history=(self.out/'factorial-history.jsonl').open('w',buffering=1)

 def apply(self,frame,patches,prior,weights,initial,neural):
  cpu=lambda a:a.detach().cpu().numpy().copy()
  packet=dict(frame=int(frame),rho=cpu(prior),weight=cpu(weights),neural=cpu(neural))
  intervene(patches,prior,weights,initial,neural,self.I,self.P)
  count=int(neural.sum());row=dict(frame=int(frame),neural_points=count,direct_NN_initialization_points=count if self.I else 0,persistent_NN_prior_points=count if self.P else 0,native_unchanged=True)
  self.history.write(json.dumps(row)+'\n');self.rows.append(row);self.packets.append(packet)
  if int(frame) in (0,1,7,40,120,300,900,1799,3597):
   np.savez_compressed(self.out/f'factorial-audit-{int(frame):06d}.npz',initial=cpu(initial),patches=cpu(patches),prior=cpu(prior),weights=cpu(weights),neural=cpu(neural),I=self.I,P=self.P)

 def close(self):
  self.history.close()
  np.savez_compressed(self.out/'neural-birth-packet.npz',frame=np.array([p['frame'] for p in self.packets]),rho=np.stack([p['rho'] for p in self.packets]),weight=np.stack([p['weight'] for p in self.packets]),neural=np.stack([p['neural'] for p in self.packets]))
  result=dict(mode=self.mode,frames=len(self.rows),neural_points=sum(r['neural_points'] for r in self.rows),direct_initialization=self.I,persistent_prior=self.P,native_unchanged=True,scope='Direct assignment intervention. Prior effects on past BA states may indirectly affect the unchanged last3frame median initialization rule.')
  (self.out/'factorial-summary.json').write_text(json.dumps(result,indent=2))
