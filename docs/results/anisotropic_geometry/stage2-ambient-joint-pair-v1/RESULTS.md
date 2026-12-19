# Sphere Stage-II incomplete execution

Host exit code 125. The frozen batch stopped on a mandatory failure. Preserve the captured native receipts and partial evidence. No automatic retry was performed.

- N-A/reference: complete, see receipt
- N-A/compatibility: complete, see receipt
- T-A/reference: complete, see receipt
- T-A/compatibility: complete, see receipt
- N-A/Final-Ambient-Joint: complete, see receipt
- T-A/Final-Ambient-Joint: complete, see receipt
- N-A/held: failed, SignatureError: Refined component/contrast absolute convergence failed

## Host console tail

```text
Traceback (most recent call last):
  File "/workspace/experiments/run_sphere_stage2_joint.py", line 97, in <module>
    main()
  File "/workspace/experiments/run_sphere_stage2_joint.py", line 85, in main
    held_dispatch(r,args,p)
  File "/workspace/experiments/run_sphere_stage2_joint.py", line 41, in held_dispatch
    return execute(f,args,p,'held')
  File "/workspace/experiments/render_bell_practical_joint_gate23.py", line 246, in execute
    with patch.object(torch,'load',forbidden_load):run_with_cleanup(work,torch)
  File "/workspace/benchmarks/generate_bell_e11.py", line 218, in run_with_cleanup
    result=work()
  File "/workspace/experiments/render_bell_practical_joint_gate23.py", line 245, in work
    with torch.no_grad():held(f,args,p,torch,tracer,record,charge,r)
  File "/workspace/experiments/sphere_stage2_held.py", line 173, in held
    state,refined,gates=integrate_oracle(oracle,params,oracle_tracer,torch,charge,light,record,c,oracle_total)
  File "/workspace/experiments/sphere_stage2_held.py", line 224, in integrate_oracle
    return reference.paired(view['pixel_indices'],fetch,roles,total,128)
  File "/workspace/experiments/bell_illumination_reference_gate15.py", line 56, in paired
    states,refined = solver(dict(oracle=dict(pixels=pixels,rows=np.arange(len(pixels)))),role_fetch,previous)
  File "/workspace/benchmarks/bell_geometry_rgb_gate12.py", line 238, in paired
    pix=choose(states,done)
  File "/workspace/experiments/bell_illumination_reference_gate15.py", line 52, in shared_choose
    return choose({name:dict(state,components=state['components'][:,:,i:i+1])
  File "/workspace/benchmarks/bell_geometry_rgb_gate12.py", line 222, in choose
    require(not (absolute&refined).any(),'Refined component/contrast absolute convergence failed')
  File "/workspace/infrastructure/signatures.py", line 23, in require
    raise SignatureError(message)
infrastructure.signatures.SignatureError: Refined component/contrast absolute convergence failed
```

[Completed-history analysis, validation comparisons, numerical failure diagnosis and remaining-work recommendation](VALIDATION_AND_DIAGNOSIS.md).
