"""Observe upstream ray permutations and RNG without drawing new random numbers."""
from contextlib import contextmanager, ExitStack
import hashlib
import json
from unittest.mock import patch

import numpy as np

from infrastructure.signatures import require
from scientific_variants.geometry_tensor_ide_v1 import bind_method


def append(stream, row):
    stream.write(json.dumps(row,allow_nan=False)+'\n')


class RayLedger:
    def __init__(self, out, stream, torch, caps):
        self.out, self.stream, self.torch, self.caps = out, stream, torch, caps
        self.order = None
        self.shuffles = self.steps = 0

    def permutation(self, indices):
        require(indices.device.type=='cpu' and self.shuffles<self.caps['shuffle_permutations'],
                'Unexpected native ray shuffle')
        source = indices.numpy()
        order = source.astype('<i4') if self.order is None else self.order[source]
        self.shuffles += 1
        self.order = order
        np.save(self.out/f'composed-ray-order-{self.shuffles}.npy',order,allow_pickle=False)

    def sample(self, start, count, step):
        require(self.steps==step<self.caps['updates'] and count==512 and self.order is not None
                and 0<=start<=len(self.order)-count, 'Native ray observation drift')
        rng = self.torch.get_rng_state(), self.torch.cuda.get_rng_state()
        for data in (self.order[start:start+count], *(state.numpy() for state in rng)):
            self.stream.write(hashlib.sha256(data).digest())
        self.steps += 1


@contextmanager
def observe(renderer, native_loss, out, torch, caps, report):
    with ExitStack() as stack:
        stream=stack.enter_context((out/'ray-and-rng.sha256').open('xb'))
        stability=stack.enter_context((out/'initial-stability.jsonl').open('x'))
        ledger=RayLedger(out,stream,torch,caps)
        cls=renderer.NeROShapeRenderer
        shuffle=bind_method(cls._shuffle_train_batch, [
            ("    for k, v in self.train_batch.items():", "    trace(shuffle_idxs)\n    for k, v in self.train_batch.items():")
        ], trace=ledger.permutation)
        step=bind_method(cls.train_step, [
            ('    # fetch to gpu','    trace(self.train_batch_i, rn, step)\n    # fetch to gpu')
        ], trace=ledger.sample)
        call=native_loss.__call__

        def loss(self, data_pr, data_gt, step, *args, **kwargs):
            answer=call(self,data_pr,data_gt,step,*args,**kwargs)
            if data_gt and 'step' in data_gt and step<1000:
                with torch.no_grad():
                    norm=torch.norm(data_pr['sdf_pts'],dim=-1)
                    sdf=data_pr['sdf_vals']
                    small,large=norm<.1,norm>1.05
                    inner=torch.clamp(sdf[small]-(norm[small]-.1),min=0.)
                    outer=torch.clamp((norm[large]-1.05)-sdf[large],min=0.)
                    inner_mean=float(inner.mean()) if inner.numel() else 0.
                    append(stability,dict(step=step,inner_count=int(inner.numel()),outer_count=int(outer.numel()),
                        inner_positive=int((inner>0).sum()),outer_positive=int((outer>0).sum()),
                        inner_hinge_mean=inner_mean,inner_denominator_active=inner_mean>1e-5,
                        outer_denominator_active=int((outer>1e-5).sum()),
                        losses={k:float(v.item()) for k,v in answer.items()}))
            return answer

        for target,name,replacement in ((cls,'_shuffle_train_batch',shuffle),(cls,'train_step',step),
                                        (native_loss,'__call__',loss)):
            stack.enter_context(patch.object(target,name,replacement))
        try:
            yield
        finally:
            report.update(observed_ray_batches=ledger.steps, observed_shuffles=ledger.shuffles)
