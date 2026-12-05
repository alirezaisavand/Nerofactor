"""Preparation-only decoder cost fixture on artificial CPU tensors."""
import json
from pathlib import Path
import platform
import resource
import statistics
import sys
import time

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.geometry_appearance_gate26 import view
from scientific_variants import geometry_appearance_gate27 as g

torch.set_num_threads(4);torch.set_num_interop_threads(1)
seed=715
net=g.lighting_decoder(seed)
torch.manual_seed(seed)
rows=torch.tensor([[.13,-.11,.23,*view(36,83+3*i),.34,.19] for i in range(16)],dtype=torch.float64)
u=torch.tensor([[.021,-.033]]*16,dtype=torch.float64)
frame,wo=g.frame_and_view(rows,u)
rgb0=torch.tensor([.09,.13,.085],dtype=torch.float64)
def measure(function):
    records=[]
    for i in range(9):
        net.zero_grad(set_to_none=True)
        begin=time.perf_counter()
        function()
        if i:
            records.append(time.perf_counter()-begin)
    return {'median_seconds':statistics.median(records),'max_seconds':max(records)}
r={}
feat=g.native_features('A',frame,wo,rows[:,6:])
r['A_decoder_forward_backward']=measure(lambda:net(feat).sum().backward())
for order in (4,6,8,12):
    wi,w,f=g.slope_samples(frame,wo,rows[:,6:],order)
    sh=g.sh(wi);weight=g.kernel_weight(w,f,rgb0)
    r[f'D_{4*order*order}_fit_16_cached']=measure(lambda:g.integrate_learned(net,sh,weight).sum().backward())
    def evaluate():
        x=u.clone().requires_grad_(True)
        energy=torch.ones(len(rows),3)
        p=g.predict(net,'D',rows,x,energy,rgb0,order)
        for channel in range(3):
            torch.autograd.grad(p[:,channel].sum(),x,retain_graph=channel<2)
    r[f'D_{4*order*order}_normal_gradient_16_live']=measure(evaluate)
r['cpu_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
print(json.dumps({'fixture':'CPU forward and backward on artificial local inputs','threads':4,'batch':16,'parameters':170246,'optimizer_updates':0,'checkpoint_loads':0,'python':platform.python_version(),'torch':torch.__version__,'timings':r},indent=2))
