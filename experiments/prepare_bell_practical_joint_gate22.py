"""Bind the authenticated geometry and truth-free numeric observation pools for review."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from benchmarks import bell_practical_gate22_v2 as b
from benchmarks import bell_joint_gate20 as recipe
from experiments.donut_reconstructed_geometry_v1 import save

SHA='399246e93e54d992e7112c3437dc7bd0e39478e3fd30f15b561899074b768460'


def main():
    f=b.plan(SHA);root=Path(f['host_output']);handoff=b.read(root/'handoff-review.json')
    b.require(handoff['geometry_and_support_eligible'] and handoff['step']==300000,'Eligible fixed endpoint required')
    b.check(root/'evaluate/300000/candidate.ply',handoff['mesh'])
    original=recipe.read(recipe.ROOT/recipe.FREEZE)
    out=b.ROOT/'docs/results/publication_gate22/complete-v2'
    evaluation=root/'joint-evaluation';evaluation.mkdir()
    records={c:dict(v,split='fitting',file_path=str(root/'joint-fitting'/f'{c}.npz'))
             for c,v in handoff['fitting_inventory'].items()}
    for c,v in records.items():
        path=b.check(Path(v['file_path']),v['file'])
        with np.load(path,allow_pickle=False) as z:
            b.require(set(z.files)=={'pixel_indices','position','normals','outgoing','linear_rgb'},'Truth leaked into fitting pool')
    staged=b.read(root/'acquisition-verified.json')
    for c in f['splits']['validation']+f['splits']['held_view_nvs']:
        with np.load(root/f'evaluate/300000/rasters/{c}.npz',allow_pickle=False) as z:
            rgb=np.load(b.check(root/f'acquisition/linear/{c}.npy',staged['files'][f'linear/{c}.npy']),allow_pickle=False)
            obs=b.material_observations(z['reconstructed_hit'],z['reconstructed_position'],z['reconstructed_normal'],z['directions'],rgb)
            save(evaluation/f'{c}.npz',obs)
            records[c]=dict(eligible=len(obs['pixel_indices']),miss=int((~z['reconstructed_hit']).sum()),
                nonpositive=int(z['reconstructed_hit'].sum())-len(obs['pixel_indices']),file=b.item(evaluation/f'{c}.npz'),
                file_path=str(evaluation/f'{c}.npz'),split='validation' if c in f['splits']['validation'] else 'held')
    points=sum(r['eligible'] for r in records.values());calls=sum((r['eligible']+511)//512 for r in records.values())
    fitting=sum(records[c]['eligible'] for c in f['splits']['train'])
    held=sum(records[c]['eligible'] for c in f['splits']['held_view_nvs'])
    independent=b.light.angular_work(held,128,1)['shadow_directions']
    data=dict(status='data_bound_protocol_prepared_pending_training_adapter_and_execution_freeze',execution_authorized=False,
        protocol='bell-practical-final-ambient-joint-proposal-gate22-v2',geometry_variant=f['variant'],
        geometry_source_commit=f['scientific_commit'],executed_source_commit=handoff['source'],geometry_handoff=b.item(root/'handoff-review.json'),
        geometry_checkpoint=handoff['checkpoint'],mesh=handoff['mesh'],mesh_path=str(root/'evaluate/300000/candidate.ply'),
        geometry_evaluation=b.item(root/'evaluate/evaluation.json'),training_admission=b.item(out/'training-admission.json'),
        acquisition=b.item(root/'acquisition-verified.json'),splits=f['splits'],observations=records,
        fitting_observations=fitting,held_observations=held,all_evaluation_observations=points,
        seed=6033,updates=10000,batch_size=512,total_photometric_exposures=5120000,
        effective_fitting_passes=5120000/fitting,recipe_source=recipe.item(recipe.ROOT/recipe.FREEZE),
        recipe_source_path=recipe.FREEZE,recipe_arm=recipe.AMBIENT,initialization=original['initialization'],
        policy=original['policy'],learned_light=original['learned_light'],material_recipe={k:original['arms'][recipe.AMBIENT][k] for k in ('representation','spatial_policy','initial')},
        scientific_shader_policy=dict({k:v for k,v in original['shader'].items()
            if k not in ('known_environment','illumination_mode')},illumination_mode='learned_directional_v1'),
        evaluation_steps=[0,2000,4000,6000,8000,10000],
        regularization='same Final-Ambient-Joint objective including diffuse-white .01; no added surface-Q',
        training_work=dict(optimizer_returns=10000,shader_calls=10034+48*calls,
                           shadow_rays=(10000*512+34*24+48*points)*1536,
                           component_reverse_sweeps=30,tensor_admission_predictor_calls=2,tensor_admission_reverse_sweeps=2),
        independent_evaluation_ceiling=dict(reconstructed_shadow_directions=independent,
             BRDF_point_directions=2*independent,component_point_directions=5*independent,
             analytic_environment_point_directions=2*independent,learned_environment_point_directions=independent),
        optional_missing_third_truth=dict(maximum_points=330,maximum_refinement=128,
             shadow_and_BRDF_each=b.light.angular_work(330,128,1)['shadow_directions']),
        independent_compatibility=dict(points=24,maximum_refinement=24,
             shadow_and_BRDF_each=b.light.angular_work(24,24,1)['shadow_directions']),
        planned_resources=dict(gpu=0,image=original['image'],backend=original['backend'],CPU_threads=4,RAM_GiB=64,
             cuda_fraction=.25,pids=128,reference_seconds=3600,training_seconds=9000,
             held_seconds=10800,file_verification_seconds=600,analysis_seconds=2400,
             whole_seconds=27000,kill_grace=30,outputs_total_GiB=10,training_outputs_GiB=8),
        proposed_output='/home/isavand/paper/evidence/bell-practical-joint-gate22-477f7f0f6cb94bec9c560697b6abfd7e',
        checkpoint_loads='five newly emitted 2k/4k/6k/8k/10k CPU roundtrips; no historical checkpoint deserialization',
        scope='geometry-only fitting support, original linear targets, geometry-specific visibility, unknown directional illumination')
    with np.load(Path(records['58']['file_path']),allow_pickle=False) as z:
        ids=z['pixel_indices'][np.linspace(0,len(z['pixel_indices'])-1,24,dtype=int)].tolist()
    data['compatibility_panel']=dict(camera=58,pixel_ids=ids,
        selection='24 evenly spaced positive-facing reconstructed observations',
        material=dict(linear_color=[.3,.4,.2],metallic=.25,widths_major_minor=[.35,.2],director_projection_world_vector=[1,2,3]),
        analytic_light='L1 only inside isolated reference/native admission',same_original_numeric_thresholds=True)
    b.write(out/'joint-recovery-inputs.json',data)
    print(fitting,held,points,data['training_work'])


if __name__=='__main__':main()
