from pathlib import Path
import runpy

import numpy as np
import pytest
from scipy.special import sph_harm

from benchmarks import geometry_appearance_gate26 as m
from benchmarks.beckmann_reflectance_v2 import integrate
from experiments import geometry_appearance_gate26 as experiment


def test_transported_frame_keeps_axes_and_widths():
    offsets=np.array([[0,0],[.03,-.04],[-.1,.07]])
    f=m.transported(offsets,.71)
    np.testing.assert_allclose(f.transpose(0,2,1)@f,np.broadcast_to(np.eye(3),f.shape),atol=1e-15)
    np.testing.assert_allclose(np.linalg.det(f),1,atol=1e-15)
    np.testing.assert_allclose(np.arccos(f[:,2,2]),np.linalg.norm(offsets,axis=1),atol=1e-14)
    np.testing.assert_allclose(f[1:,0,2]/f[1:,1,2],offsets[1:,0]/offsets[1:,1],atol=1e-14)


def test_slope_energy_matches_accepted_reflectance_and_stage_identity():
    n=m.transported([[.04,.01],[-.01,-.03]],.7)
    wo=m.view(47,31)
    width=(.31,.16)
    color=np.array([.29,.44,.34])
    metal=.6
    # Grey constant environment isolates the exact directional reflectance.
    light=m.Environment(dict(ambient=[1.,1.,1.],lobes=[dict(axis=[0,0,1],RGB=[0.,0.,0.],power=4)]),lambda *x:None)
    f0=.04*(1-metal)+metal*color
    rgb,energy,moments=m.physical_specular(n,wo,width,f0,[light],24,lambda *x:None,bands=True)
    accepted=integrate(wo@n,np.tile(width,(2,1)),np.tile(color,(2,1)),np.repeat(metal,2),24)['specular']
    np.testing.assert_allclose(rgb[:,0],accepted,atol=1e-15)
    np.testing.assert_allclose(energy,accepted,atol=1e-15)
    np.testing.assert_array_equal(moments,0)
    value,_,_=m.appearance(n,wo,width,color,metal,[light],np.full((256,256,2),.1),24,lambda *x:None)
    np.testing.assert_allclose(value[:,m.METHODS.index('E')],value[:,-1],atol=1e-15)


def test_native_basis_and_gate24_zonal_contraction():
    import torch
    from scientific_variants.geometry_tensor_ide_v1 import quadrupole
    root=Path(__file__).resolve().parents[2]
    native=runpy.run_path(str(root/'scientific_sources/geometry_g/utils/ref_utils.py'))
    table=native['get_ml_array'](5)
    assert tuple(dict.fromkeys(table[1]))==m.DEGREES
    raw=np.array([.2,-.31,.63])
    direction=raw/np.linalg.norm(raw)
    theta=np.arctan2(direction[1],direction[0])
    phi=np.arccos(direction[2])
    actual=np.array([(direction[0]+1j*direction[1])**k*sum(
        native['sph_harm_coeff'](l,k,j)*direction[2]**j for j in range(l-k+1)) for k,l in table.T])
    np.testing.assert_allclose(actual,sph_harm(*table,theta,phi),atol=1e-9)
    q=np.array([[.1,.02,-.04],[.02,-.18,.07],[-.04,.07,.08]])
    real,imag=quadrupole(torch.from_numpy(q[None]))
    complex_m=(real+1j*imag).numpy()[0]
    harmonics=actual[2:5].conj()
    native=np.real(harmonics@complex_m+harmonics[1:]@complex_m[1:])*(4*np.pi/5)
    np.testing.assert_allclose(native,1.5*direction@q@direction,atol=1e-14)


def test_step_replay_and_precharge_limit():
    center=np.array([.05,.06])
    h=.003
    points=experiment.stencil(center,h)
    vals=points@np.array([.2,.45])
    np.testing.assert_allclose(experiment.derivative(vals,h,True),[.2,.45],atol=1e-14)
    work=experiment.Work(8,100)
    work.charge('test',8)
    with pytest.raises(experiment.Limit,match='ceiling'):
        work.charge('test',1)
    assert work.count=={'test':8}
