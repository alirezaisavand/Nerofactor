"""Reuse the Gate 16 trainer and add one bounded photometric update rule."""
from pathlib import Path
import argparse
import signal
import sys
import time
from types import FunctionType

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_information_gate17 as m
from experiments import bell_tensor_gate16_v2 as g16
from experiments import bell_tensor_held_gate16 as held


def trainer_source():
    return g16.replace(g16.trainer_source(),(
        ("                        with acquisition.sampling_step(step,torch):",
         "                        acquisition.refresh_information(step,shader,pp,pool,tracer)\n"
         "                        with acquisition.sampling_step(step,torch):"),
        ("                        loss.backward()",
         "                        update=acquisition.information_correction(step,photo,o['Q_local'],pp,nn)\n"
         "                        if update is not None:\n                            loss=loss+update\n"
         "                        loss.backward()"),
        ("        storage.reconcile()\n        report['outputs']={p.as_posix()",
         "        report['information']=acquisition.information_complete()\n"
         "        storage.reconcile()\n        report['outputs']={p.as_posix()"),
    ))


class InformationObserver:
    def __init__(self,f,out,storage,like,pool,tracer):
        import torch
        from benchmarks.bell_reference_e11 import basis, environment
        from experiments.bell_quadrature_e11e import midpoint_grid, query_visibility
        from scientific_variants.bell_information_preconditioner_gate17 import frame_map
        from scientific_variants.donut_tensor_d8 import frame

        start=time.monotonic()
        self.policy=f['information_policy']
        self.work=f['information_work']
        self.out,self.storage=out,storage
        position,normal,views,targets=m.probe_inputs(f,pool)
        grid,solid_angle=midpoint_grid(self.policy['grid'])
        self.points=like.new_tensor(position)
        self.normals=like.new_tensor(normal)
        self.frames=frame(self.normals.flatten(0,1)).reshape(*normal.shape,2)
        self.position,self.normal,self.frame=self.points[:,0],self.normals[:,0],self.frames[:,0]
        n=like.new_tensor(normal,dtype=torch.float64)
        self.views=like.new_tensor(views,dtype=torch.float64)
        self.targets=like.new_tensor(targets,dtype=torch.float64)
        local=like.new_tensor(grid,dtype=torch.float64)
        self.directions,self.weights,self.transport,self.visible_counts=[],[],[],[]
        self.normals_exact=n
        m.require(views.shape[0]*views.shape[1]*len(local)==self.work['incident_shadow_directions'],
                  'Probe visibility cap differs')
        for i,normal_exact in enumerate(n):
            t,b=basis(normal_exact)
            wi=local[None,:,0,None]*t[:,None]+local[None,:,1,None]*b[:,None]+local[None,:,2,None]*normal_exact[:,None]
            mask,_=query_visibility(torch,tracer,self.points[i],wi)
            self.visible_counts.append(mask.sum(-1).tolist())
            self.directions.append(wi)
            self.weights.append(environment(wi,f['lights']['L1'])*(solid_angle*local[None,:,2]*mask)[...,None])
            self.transport.append(frame_map(self.normal[i:i+1].expand_as(self.normals[i]),self.normals[i],
                                            self.frame[i:i+1].expand_as(self.frames[i]),self.frames[i]))
        self.totals=like.new_zeros(6,dtype=torch.float64)
        self.refreshes=[]
        self.sampled_update_times=[]
        self.adjustment=None
        torch.cuda.synchronize()
        self.setup_seconds=time.monotonic()-start

    def refresh(self,step,shader):
        import torch
        from scientific_variants.donut_tensor_d8 import brdf
        from scientific_variants.bell_information_preconditioner_gate17 import decode, encode, information

        torch.cuda.synchronize()
        start=time.monotonic()
        with torch.no_grad():
            q,u,kd,metal=shader.predict_tensor(self.points.flatten(0,1),self.normals.flatten(0,1))
            m.require(torch.equal(u,self.frames.flatten(0,1)),'Probe frame differs from Ambient')
            z=torch.cat((encode(q,self.policy['physical_scale']),
                         torch.cat((kd,metal),-1).double()/self.policy['scalar_scale']),-1).reshape(*self.views.shape[:2],7)
        stats,adjustments,jacobians,residuals=[],[],[],[]
        for i,views in enumerate(self.views):
            # Independent tensor copies recover one Jacobian per observed hit.
            x=z[i].detach().requires_grad_()
            q=decode(x[:,:3],self.policy['physical_scale'])
            scalar=x[:,3:]*self.policy['scalar_scale']
            fd,fs=brdf(q,self.frames[i].double(),self.normals_exact[i],views,
                       self.directions[i],scalar[:,:3],scalar[:,3:])
            rgb=((fd+fs)*self.weights[i]).sum(1)
            grad=[torch.autograd.grad(rgb[:,c].sum(),x,retain_graph=c<2)[0] for c in range(3)]
            jacobian=torch.stack(grad,dim=1).detach()
            # Express all tensor perturbations in the anchor frame, keeping the
            # current predicted baseline at each of the three distinct hits.
            jacobian=torch.cat((jacobian[:,:,:3]@self.transport[i],jacobian[:,:,3:]),-1)
            r=rgb.detach()-self.targets[i]
            matrix,summary=information(jacobian.cpu(),r.cpu(),self.policy)
            stats.append(dict(index=i,views=len(views),**summary))
            adjustments.append(matrix)
            jacobians.append(jacobian)
            residuals.append(r)
        self.adjustment=torch.stack(adjustments).to(z.device)
        path=self.out/f'information-{step:05d}.npz'
        np.savez_compressed(path,jacobians=torch.stack(jacobians).cpu().numpy(),residuals=torch.stack(residuals).cpu().numpy(),
                            adjustment=self.adjustment.cpu().numpy(),coordinates=z.cpu().numpy())
        self.storage.file(path)
        torch.cuda.synchronize()
        self.refreshes.append(dict(completed_updates_before=step, seconds=time.monotonic()-start, probes=stats))

    def correction(self,step,photo,q,position,normals):
        import torch
        from scientific_variants.donut_tensor_d8 import frame
        from scientific_variants.bell_information_preconditioner_gate17 import frame_map, neighbors, photo_correction

        timed=step in self.policy['refresh_steps']
        if timed:
            torch.cuda.synchronize()
            start=time.monotonic()
        with torch.no_grad():
            index,weight=neighbors(position,normals,self.position,self.normal,self.policy)
            keep=weight>0
            # Identity transport for uncovered rows, including antipodal candidates.
            target=frame(normals)
            source_normal=torch.where(keep[:,None],self.normal[index],normals)
            source_frame=torch.where(keep[:,None,None],self.frame[index],target)
            transport=frame_map(source_normal,normals,source_frame,target)
            adj=transport@self.adjustment[index]@transport.transpose(-1,-2)*weight[:,None,None]
        correction,stats=photo_correction(photo,q,adj,self.policy['physical_scale'])
        with torch.no_grad():
            self.totals[0]+=keep.sum()
            self.totals[1]+=weight.sum()
            if stats is not None:
                self.totals[2]+=1
                self.totals[3:]+=stats
        if timed:
            torch.cuda.synchronize()
            self.sampled_update_times.append(time.monotonic()-start)
        return correction

    def finish(self):
        p=self.policy
        m.require([r['completed_updates_before'] for r in self.refreshes]==p['refresh_steps'],
                  'Incorrect information refresh stream')
        rows,weight,batches,raw,delta,inner=self.totals.tolist()
        m.require(0<batches<=self.work['correction_batches_max'] and 0<weight<=rows<=512*self.work['correction_batches_max'],
                  'Information adjustment was unapplied or exceeded work limit')
        return dict(policy=p,work=self.work,setup_seconds=self.setup_seconds,refreshes=self.refreshes,
                    visible_directions_by_observation=self.visible_counts,
                    sampled_cotangent_seconds=self.sampled_update_times,applied_batches=int(batches),
                    additional_cotangent_reverse_sweeps=2*int(batches),covered_exposures=int(rows),taper_sum=weight,
                    preconditioned_batches_exposures=512*self.work['correction_batches_max'],
                    log_coordinate_cotangent_squared_sum=raw,correction_squared_sum=delta,
                    cotangent_correction_inner_product_sum=inner)


class Acquisition(g16.Acquisition):
    freeze=staticmethod(m.freeze)
    runtime=FunctionType(g16.Acquisition.runtime.__code__,dict(g16.Acquisition.runtime.__globals__,m=m))
    observer=None

    def refresh_information(self,step,shader,like,pool,tracer):
        if step in self.f['information_policy']['refresh_steps']:
            if self.observer is None:
                # Read frozen probe rows through the underlying array, never the
                # observer that consumes one main photometric batch per update.
                probes=dict(pool,position=self.record.values)
                self.observer=InformationObserver(self.f,self.args.output,self.storage,like,probes,tracer)
            self.observer.refresh(step,shader)

    def information_correction(self,step,photo,q,position,normals):
        if self.observer is not None:
            return self.observer.correction(step,photo,q,position,normals)
        return None

    def information_complete(self):
        m.require(self.observer is not None,'No fitting information was evaluated')
        summary=self.observer.finish()
        self.storage.json(self.args.output/'information.json',summary)
        return {key:summary[key] for key in ('policy','work','setup_seconds','applied_batches',
                    'additional_cotangent_reverse_sweeps','covered_exposures','taper_sum')}


def bind(function, **bindings):
    return FunctionType(function.__code__,dict(function.__globals__,m=m,**bindings))


def validate_capture(z,pixels,grid,count):
    m.require(count==1,'Unexpected Gate 17 role count')
    held.reference.validate_capture(z,pixels,grid,count)


def solve(pixels,fetch,roles,total):
    return held.reference.paired(pixels,fetch,roles,total,m.g15.REFINE_HELD)


def main():
    from experiments.analyze_bell_information_gate17 import verify_training, analyze

    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('preflight',*m.PHASES,'verify-training','verify-held','analyze'))
    for flag in ('commit','freeze-sha256','authorization-sha256'):
        cli.add_argument('--'+flag,required=True)
    cli.add_argument('--authorization',type=Path)
    args=cli.parse_args()
    args.freeze=m.ROOT/m.FREEZE
    f=m.freeze(args.freeze,args.freeze_sha256)
    batch=Path(f['host_output'])
    native=args.phase in m.PHASES
    if args.phase!='preflight':
        args.authorization=Path('/authorization.json') if native else batch/'authorization.json'
    m.require(args.authorization is not None and len(args.commit)==40
              and m.digest(args.authorization)==args.authorization_sha256
              and m.read(args.authorization)==m.authorization(f,args.commit,args.freeze_sha256),
              'Exact separate Gate 17 approval required')
    p=m.paths(f,native)
    if args.phase=='preflight':
        m.require(not batch.exists() and batch.parent.is_dir(),'Fresh Gate 17 output required')
        m.archives(f,p)
        m.control(f,p)
        m.g15.parent.admit(p)
        m.check(m.ROOT/m.PROBES,f['probe_geometry'])
        print(batch,f['image'],sep='\n')
        for key,path in p.items():
            print(str(path)+'\t/inputs/'+key)
        return
    if args.phase==m.ARM:
        bind(g16.native.train,trainer_source=trainer_source,Acquisition=Acquisition)(f,args,p)
        return
    if args.phase=='held':
        bind(held.execute,solve=solve,validate_capture=validate_capture)(f,args,p)
        return
    verify_held=bind(held.verify,solve=solve)
    m.require(m.digest(batch/'freeze.json')==args.freeze_sha256
              and (batch/'image-id.txt').read_text().strip()==f['image'],'Foreign Gate 17 batch')
    phases=m.PHASES if args.phase=='analyze' else (m.ARM if args.phase=='verify-training' else 'held',)
    for phase in phases:
        m.require((batch/f'{phase}-exit-code.txt').read_text().strip()=='0'
                  and (batch/f'{phase}-container-absent.txt').read_text().strip()=='absent',
                  'Incomplete owned phase cleanup or exit')
    if args.phase=='verify-training':
        verify_training(f,args,p,batch)
    elif args.phase=='verify-held':
        verify_held(f,args,p,batch)
    else:
        verify_held(f,args,p,batch)
        analyze(f,args,p,batch)
    print(f'Gate 17 {args.phase} completed')


if __name__=='__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted)
    main()
