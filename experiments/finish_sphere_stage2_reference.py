"""Complete the authorized reference with saved-file checks and a new optimizer proposal."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from time import monotonic

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import analyze_sphere_stage2_reference as audit
from experiments import sphere_stage2_joint_plan as plan
from infrastructure.signatures import require

RESULT='docs/results/anisotropic_geometry/stage2-linear-reference-v1'
g=audit.g


def finish(normal_reader):
    root=audit.ref.OUTPUT
    out=audit.ANALYSIS
    docs=plan.ROOT/RESULT
    require(not (docs/'completion.json').exists() and not out.exists(),'Consumed file-only completion')
    require(not subprocess.check_output(['git','-C',str(plan.ROOT),'status','--porcelain'],text=True).strip(),
            'Reference completion requires clean preparation source')
    stamp=monotonic()
    status=dict(source=audit.ORIGINAL,output=str(root),analysis=str(out),optimizer_updates=0,
                checkpoint_reads=0,additional_render_calls=0,additional_geometry_rays=0)
    try:
        audit.audit(root,out,normal_reader)
        plan.stage_inputs(root,out)
        f=plan.proposal()
        g.write(plan.ROOT/plan.FREEZE,f)
        seal=g.read(out/'seal.json')
        verification=g.read(root/'reference-verification.json')
        radiometric=g.read(out/'radiometric-audit.json')
        receiving=g.read(out/'receiving-audit.json')
        rows=radiometric['rows']
        original=[x['RGB_code_RMS'] for x in verification['rows'] if x['RGB_code_RMS'] is not None]
        summary=dict(status='complete',reference_seal=g.item(out/'seal.json'),
            stage2_freeze=g.item(plan.ROOT/plan.FREEZE),stage2_output=f['output'],
            rendered=len(rows),render_seconds=sum(x['seconds'] for x in rows),
            original_RGB_code_RMS_max=max(original),original_RGB_exact=sum(x==0 for x in original),
            foreground_component_relative_L2_max=max(x['foreground_closure']['relative_L2'] for x in rows),
            foreground_component_frames_failed=sum(x['foreground_closure']['relative_L2']>.02 for x in rows),
            full_component_relative_L2_max=max(x['component_relative_L2_closure'] for x in verification['rows']),
            cycles_components_admitted=f['cycles_components_admitted'],
            unseen_HDR_rotation_admitted=radiometric['unseen_HDR_rotation_admitted'],
            receiver_totals=receiving['total'],receivers={a:dict(fitting_observations=r['fitting_observations'],
                validation_observations=r['support']['evaluation_observations'],training_work=r['training_work'],
                index_sha256=r['index_sha256'],held_work=r['held_work']) for a,r in f['receivers'].items()},
            work=f['resources'],original_execution=g.read(root/'execution.json'),outputs=seal)
        for path in (out/'seal.json',out/'radiometric-audit.json',out/'receiving-audit.json',
                     root/'reference-verification.json',root/'receiving-inventory.json',root/'execution.json'):
            copyfile(path,docs/path.name)
        g.write(docs/'summary.json',summary)
        from PIL import Image,ImageOps,ImageDraw
        cameras=list(audit.pair.HELD)[::2]
        panel=Image.new('RGB',(240*len(cameras),2*260),'white')
        draw=ImageDraw.Draw(panel)
        for i,c in enumerate(cameras):
            for j,light in enumerate(('original','rotated')):
                with Image.open(root/light/'0'/f'{c:04}'/'agx.png') as im:
                    panel.paste(ImageOps.contain(im.convert('RGB'),(240,240)),(i*240,j*260+20))
                draw.text((i*240+5,j*260+4),f'{c}: {light}',fill='black')
        panel.save(docs/'held-recapture.png')
        lines=['# Sphere scene-linear prerequisite results','',
            f"All {len(rows)} reference renders completed in {summary['render_seconds']/3600:.2f} rendering hours.",
            f"The original RGB replay has maximum RMS {max(original):.5f} codes, with {sum(x==0 for x in original)}/100 pixel-exact images.",
            f"Component closure maximum relative L2 is {summary['full_component_relative_L2_max']:.5f} over full rasters and {summary['foreground_component_relative_L2_max']:.5f} on foreground.",
            f"Component claims admitted: **{summary['cycles_components_admitted']}**. {summary['foreground_component_frames_failed']} foreground frames exceed .02.",
            'The prescribed +90 degree HDR rotation beats the wrong-rotation control on every rotated held camera. The frozen capture source rotates the finite-radius point light with the environment.','',
            '## Receiving observations','',
            '| Arm | Fitting | Validation | Shadow slots | Independent held shadow ceiling |',
            '|---|---:|---:|---:|---:|']
        for a,r in f['receivers'].items():
            lines.append(f"| {a} | {r['fitting_observations']:,} | {r['support']['evaluation_observations']:,} | {r['training_work']['shadow_rays']:,} | {r['held_work']['shadow_directions']:,} |")
        lines+=['','All valid positive-facing receiver observations are retained, including unmatched/excess hits. See the per-view receiving audit for support denominators.',
            'The matched Stage-II protocol uses the same fresh Final-Ambient-Joint recipe, original .01 diffuse-white term, seed and 10k endpoint on both meshes. The control isolates frozen receiving geometry under a common Beckmann surrogate and original/rotated HDR-only direct lighting. The original Cycles references also include the local point source and indirect transport; their comparisons retain that model discrepancy.','',
            f"Freeze SHA-256 `{summary['stage2_freeze']['sha256']}`.",f"Reference audit seal SHA-256 `{summary['reference_seal']['sha256']}`.",
            'Stage-II optimization awaits separate approval.']
        (docs/'RESULTS.md').write_text('\n\n'.join(lines[:6])+'\n'+'\n'.join(lines[6:])+'\n')
        status.update(status='complete',summary=g.item(docs/'summary.json'))
    except BaseException as exc:
        status.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        status['seconds']=monotonic()-stamp
        g.write(docs/'completion.json',status)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--normal-reader',type=Path,required=True)
    args=parser.parse_args()
    finish(args.normal_reader)
