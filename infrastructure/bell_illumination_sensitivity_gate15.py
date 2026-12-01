"""Tiny cached angular experiment. The full seven-coordinate Jacobian is evaluation-only."""
import numpy as np

from benchmarks import bell_illumination_gate15 as m
from benchmarks.donut_recovery_v1 import numeric


def encode(widths, theta, color, metal):
    log_widths = np.log(widths)
    anisotropy = (log_widths[0]-log_widths[1])/2
    return np.array([log_widths.mean(),anisotropy*np.cos(2*theta),anisotropy*np.sin(2*theta),
                     *color,float(metal)])


def decode(x, t, b):
    # Half of log(Q) in the fixed tangent basis. Eigendecomposition is only for
    # evaluating the unchanged reference kernel, with no eigenvector differentiation.
    mean,a,c = x[:3]
    log_widths, axes = np.linalg.eigh([[mean+a,c],[c,mean-a]])
    widths = np.exp(log_widths[::-1])
    axis = axes[0,1]*t + axes[1,1]*b
    m.require(((.04<=widths)&(widths<=1)).all() and ((0<=x[3:])&(x[3:]<=1)).all(),
              'Sensitivity coordinate perturbation leaves physical range')
    return dict(widths=widths,axis=axis,color=x[3:6],metallic=x[6:])


def cases(x, t, b):
    axes = np.diag(m.SCALES)
    return [decode(v,t,b) for v in [x,*(x+s*h*axis for h in m.HALF_STEPS for axis in axes for s in (1,-1))]]


def matrices(radiance):
    # Input axes grid, light, view, case, RGB. Result grid, step, light, view, RGB, coordinate.
    p = radiance[...,1:,:].reshape(*radiance.shape[:3],len(m.HALF_STEPS),len(m.SCALES),2,3)
    diff = p[...,0,:]-p[...,1,:]
    return (diff.transpose(0,3,1,2,5,4)/ (2*np.asarray(m.HALF_STEPS))[None,:,None,None,None,None])


def report(jac):
    rows = {}
    n = jac.shape[3]
    for name, lights in (('L0',[0]),('L1',[1]),('L01',[0,1])):
        denom = np.sqrt(n*len(lights))
        fine = jac[1,1,lights].reshape(-1,7)/denom
        grid = jac[0,1,lights].reshape(-1,7)/denom
        step = jac[1,0,lights].reshape(-1,7)/denom
        error_grid, error_step = (float(np.linalg.norm(fine-x,ord=2)) for x in (grid,step))
        # Use the full right basis so structurally unobserved axes remain visible.
        _, s, v = np.linalg.svd(fine,full_matrices=True)
        padded = np.pad(s,(0,7-len(s)))
        nuisance = fine[:,3:]
        u, sn, _ = np.linalg.svd(nuisance,full_matrices=False)
        keep = sn > max(max(nuisance.shape)*np.finfo(float).eps*sn[0],error_grid+error_step)
        projected = fine[:,:3]-u[:,keep]@(u[:,keep].T@fine[:,:3])
        marginal = np.linalg.svd(projected,compute_uv=False)
        threshold = max(max(fine.shape)*np.finfo(float).eps*s[0], error_grid+error_step)
        norms = np.linalg.norm(fine,axis=0)
        bound = norms[:,None]*norms[None,:]
        cosine = np.divide(abs(fine.T@fine),bound,out=np.zeros_like(bound),where=bound>0)
        rows[name] = dict(singular_values=padded.tolist(),column_norms=norms.tolist(),
                          absolute_column_cosines=cosine.tolist(),
                          condition=float(s[0]/s[-1]) if padded[-1]>threshold else None,
                          nullity_proxy=int(np.count_nonzero(padded<=threshold)),
                          weakest_combination=v[-1].tolist(), grid_operator_delta=error_grid,
                          step_operator_delta=error_step, material_nuisance_rank=int(keep.sum()),
                          nuisance_projected_tensor_singular_values=marginal.tolist(),
                          fixed_exposure_gram_eigenvalues=(n*padded**2).tolist(),
                          fixed_exposure_units='one total RGB exposure per view, split equally over lights')
    return rows


def execute(f, p, torch, charge, save):
    from benchmarks.bell_reference_e11 import basis, environment
    from experiments.bell_highlight_pilot_e11d import kernel_axes
    from experiments.bell_quadrature_e11e import midpoint_grid, weighted_components
    with np.load(p['angles']/'outgoing-geometry.npz',allow_pickle=False) as original:
        archive = {k:original[k] for k in ('pixel_indices','camera_ids','outgoing_directions','valid','uv')}
    labels = numeric(p['oracle']/'geometry/labels/58.npz')
    rows = []
    for probe in f['sensitivity']['probes']:
        i = probe['index']
        row = np.searchsorted(labels['pixel_indices'],probe['source_pixel'])
        m.require(labels['pixel_indices'][row]==archive['pixel_indices'][i] and
                  archive['valid'][probe['views'],i].all(), 'Probe/visibility identity differs')
        n,t,b = (labels[key][row] for key in ('normals','T','B'))
        coordinates = encode(labels['widths_major_minor'][row],labels['theta_major'][row],
                             labels['color'][row],labels['metallic'][row].item())
        outputs = []
        gpu = lambda x: torch.as_tensor(np.asarray(x),dtype=torch.float64,device='cuda')
        views = gpu(archive['outgoing_directions'][probe['views'],i])
        normals = gpu(n)[None]
        tangent, bitangent = basis(normals)
        material = [dict({k:gpu(v)[None] for k,v in d.items()},n=normals) for d in cases(coordinates,t,b)]
        for grid in m.BASE:
            nodes, weight = midpoint_grid(grid)
            node = numeric(p['quadrature']/f'directions-{grid}.npz')
            np.testing.assert_array_equal(node['local_directions'],nodes)
            m.require(float(node['solid_angle_weight'])==weight,'Cached angular weights changed')
            cached = numeric(p['quadrature']/f'grid-{grid}.npz')
            np.testing.assert_array_equal(cached['pixel_indices'],archive['pixel_indices'])
            visible = np.unpackbits(cached['visibility_packed'][i],bitorder='big').astype(bool)
            m.require(len(visible)==grid*grid and visible.sum()==cached['visible_counts'][i],
                      'Cached incident visibility identity differs')
            rgb = torch.zeros((2,len(views),len(material),2,3),dtype=torch.float64,device='cuda')
            for start in range(0,len(nodes),16384):
                loc = gpu(nodes[start:start+16384])
                wi = loc[None,:,0,None]*tangent[:,None]+loc[None,:,1,None]*bitangent[:,None]+loc[None,:,2,None]*normals[:,None]
                vis = gpu(visible[start:start+len(loc)])[None].bool()
                light = [environment(wi,definition) for definition in m.LIGHTS.values()]
                charge('sensitivity_environment',2*len(loc))
                for v in range(len(views)):
                    for j,mat in enumerate(material):
                        charge('sensitivity_BRDF',len(loc))
                        charge('sensitivity_light_weighted',2*len(loc))
                        fd,fs = kernel_axes(torch,wi,views[v:v+1],mat)
                        for k,radiance in enumerate(light):
                            rgb[k,v,j] += weighted_components(torch,fd,fs,radiance,loc[None,:,2],vis,weight)[0]
            outputs.append(rgb.sum(-2).cpu().numpy())
        radiance = np.stack(outputs)
        jac = matrices(radiance)
        save(f'probe-{i}.npz',dict(radiance=radiance,jacobian=jac,coordinates=coordinates,
                                  fitting_cameras=archive['camera_ids'][probe['views']],
                                  projected_uv=archive['uv'][probe['views'],i],
                                  position=labels['position'][row],normal=n))
        rows.append(dict(probe=i,cameras=archive['camera_ids'][probe['views']].tolist(),metrics=report(jac)))
    return rows
