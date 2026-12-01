"""Focused CPU tests for acquisition routing, archive schema and sensitivity."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from benchmarks import bell_illumination_gate15 as m
from experiments import train_bell_illumination_gate15 as training
from experiments.bell_illumination_reference_gate15 import paired
from infrastructure import bell_illumination_sensitivity_gate15 as sensitivity


def test_training_overlay_compiles_and_schedule_matches_exposures():
    code = training.trainer_source()
    compile(code,'gate15-overlay','exec')
    assert len([i for i in range(10000) if m.schedule('L01',i)=='L0'])==5000
    assert all(m.schedule('L1',i)=='L1' for i in range(10000))
    assert [m.schedule('L01',i) for i in range(8)]==['L0','L1','L1','L0']*2
    assert "for light in acquisition.gate_lights:" in code
    assert "pool['linear_components'][selected,2]" not in code


def test_light_scope_and_target_switch_together():
    args = SimpleNamespace(phase='L01',output=Path('/tmp'))
    f = dict(arms={'L01':{'geometry':'oracle'}},resources={'output_bytes_per_arm':2**20})
    acq = training.Acquisition(f,{},args)
    shader = SimpleNamespace(cfg={'known_environment':m.LIGHTS['L0']})
    acq.rotated_targets = np.arange(18).reshape(6,3)
    base = np.full((6,3,3),-1.)
    pool = {'linear_components':base}
    indices = np.array([4,2])
    for step in range(4):
        light = acq.training_light(step)
        with acq.light(shader,light):
            expect = acq.rotated_targets[indices] if light=='L1' else base[indices,2]
            np.testing.assert_array_equal(acq.target(step,indices,pool),expect)
            assert shader.cfg['known_environment']==training.ActiveLightPolicy(acq)['environment']
        assert acq.active_light=='L0' and shader.cfg['known_environment']==m.LIGHTS['L0']


def test_refinement_joint_roles_use_single_visibility_capture():
    pixels = np.array([2,5,9])
    calls = []
    def fetch(ids,grid,kind):
        calls.append((kind,grid,ids['pixels'].tolist()))
        n = len(ids['pixels'])
        components = np.full((n,2,3,3),.1)
        if grid==512:
            components[1,1,1] = .11
        components[:,:,2] = components[:,:,0]+components[:,:,1]
        return dict(pixels=ids['pixels'],grid=np.array(grid),components=components,visibility=np.full(n,32,np.int64))
    values,refined,gates = paired(pixels,fetch,('L1','L01'),0,3)
    assert calls==[('base',256,[2,5,9]),('base',512,[2,5,9]),
                   ('pixel-5',1024,[5]),('pixel-5',2048,[5])]
    assert refined==[5] and all(v['passed'] for row in gates.values() for v in row.values())
    assert values['components'].shape==(2,3,2,3,3)


def test_tensor_log_coordinates_are_physically_equivalent_and_smooth_at_isotropy():
    t,b = np.eye(3)[:2]
    theta = .81
    x = sensitivity.encode([.37,.13],theta,[.3,.4,.5],.25)
    y = sensitivity.encode([.13,.37],theta+np.pi/2,[.3,.4,.5],.25)
    np.testing.assert_allclose(x,y,atol=1e-15)
    result = sensitivity.decode(x,t,b)
    np.testing.assert_allclose(result['widths'],[.37,.13],atol=1e-15)
    np.testing.assert_allclose(abs(result['axis']@(np.cos(theta)*t+np.sin(theta)*b)),1.,atol=1e-15)
    isotropic = sensitivity.encode([.25,.25],.6,[.3,.4,.5],.25)
    def q(z):
        d = sensitivity.decode(z,t,b)
        n = np.array([0,0,1])
        frame = np.stack([d['axis'],np.cross(n,d['axis'])],axis=1)
        return frame @ np.diag(d['widths']**2) @ frame.T
    eps = 1e-5
    direction = np.eye(7)[2]*eps
    derivative = (q(isotropic+direction)-q(isotropic-direction))/(2*eps)
    np.testing.assert_allclose(derivative[:2,:2],2*.25**2*np.array([[0,1],[1,0]]),atol=2e-10)


def test_spectra_use_equal_exposure_and_preserve_structural_nulls():
    rng=np.random.RandomState(6033)
    linear=rng.normal(size=(2,2,3,7))
    axes=m.SCALES*np.eye(7)
    secants=np.array([sign*step*axis for step in m.HALF_STEPS for axis in axes for sign in (1,-1)])
    perturbations=np.concatenate([np.zeros((1,7)),secants])
    raw=np.einsum('lvck,pk->lvpc',linear,perturbations)
    jac=sensitivity.matrices(np.stack([raw,raw]))
    summary=sensitivity.report(jac)
    assert summary['L0']['nullity_proxy']==1 and summary['L1']['nullity_proxy']==1
    assert summary['L01']['nullity_proxy']==0
    expected=(linear*np.array(m.SCALES)).reshape(-1,7)/2
    np.testing.assert_allclose(summary['L01']['singular_values'],np.linalg.svd(expected,compute_uv=False))
    np.testing.assert_allclose(summary['L01']['fixed_exposure_gram_eigenvalues'],
                               2*np.linalg.svd(expected,compute_uv=False)**2)
