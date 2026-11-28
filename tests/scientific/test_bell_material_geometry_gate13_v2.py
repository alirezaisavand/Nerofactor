"""CPU synthetic state dictionaries only; no native model or checkpoint load."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import numpy as np
from infrastructure.bell_material_initial_gate13_v2 import contract,initial_identity,valid_record,KEY
from experiments.bell_neural_material_e16 import state_hash
from experiments import train_bell_material_geometry_gate13 as old
from experiments import train_bell_material_geometry_gate13_v2 as new
from benchmarks import bell_material_geometry_gate13 as base
from benchmarks import bell_material_geometry_gate13_v2 as v2


class Tensor:
    def __init__(self,a,dtype=None):self.a=np.asarray(a,dtype=dtype);self.dtype=self.a.dtype;self.shape=self.a.shape
    def detach(self):return self
    def cpu(self):return self
    def numpy(self):return self.a


def fixture():
    c=contract()
    state={KEY:Tensor(list(bytes.fromhex(c['live_signature_hex'])),np.uint8),
           'material.weight':Tensor(np.arange(12,dtype=np.float32).reshape(3,4)),
           'light_pts':Tensor(np.array([[1.,0,0]],np.float32))}
    shader=SimpleNamespace(material_variant='A_corrected_core_v1',cfg=deepcopy(c['live_effective_shader']),state_dict=lambda:state)
    anchor=dict(state,**{KEY:Tensor(list(bytes.fromhex(c['anchor_signature_hex'])),np.uint8)})
    expected=dict(seed=6033,variant='A_corrected_core_v1',state_sha256=state_hash(SimpleNamespace(state_dict=lambda:anchor)))
    torch=SimpleNamespace(uint8=np.dtype('uint8'),as_tensor=lambda a,dtype:Tensor(a,dtype))
    return shader,state,expected,torch


class InitialIdentity(unittest.TestCase):
    def test_distinct_signatures_are_mathematically_required(self):
        c=contract();self.assertNotEqual(c['live_signature_hex'],c['anchor_signature_hex'])
        live=deepcopy(c['live_effective_shader']);live['known_environment']=c['anchor_effective_shader']['known_environment']
        self.assertEqual(live,c['anchor_effective_shader'])

    def test_projection_proves_all_numerical_state_without_mutating_live_tag(self):
        shader,state,expected,torch=fixture();before=state_hash(shader)
        with tempfile.TemporaryDirectory() as d:
            witness=Path(d)/'proof.json'
            initial=initial_identity(shader,base.SHADER,expected,state_hash,torch,witness)
            self.assertTrue(witness.exists());self.assertTrue(base.read(witness)['passed'])
        self.assertEqual(state_hash(shader),before)
        self.assertEqual(initial['anchor_projection_sha256'],expected['state_sha256'])
        self.assertEqual(initial['live_signature_hex'],bytes(state[KEY].numpy()).hex())
        self.assertTrue(valid_record(initial,expected))
        # This direct comparison is exactly the frozen v1 defect.
        self.assertNotEqual(before,expected['state_sha256'])

    def test_changed_weight_or_buffer_is_rejected_with_failure_witness(self):
        for key in ('material.weight','light_pts'):
            with self.subTest(key=key),tempfile.TemporaryDirectory() as d:
                shader,state,expected,torch=fixture();state[key].a.flat[0]+=1
                with self.assertRaisesRegex(ValueError,'weights/buffers differ'):
                    initial_identity(shader,base.SHADER,expected,state_hash,torch,Path(d)/'proof.json')
                self.assertFalse(base.read(Path(d)/'proof.json')['passed'])

    def test_live_wrong_signature_cannot_be_hidden_by_projection(self):
        shader,state,expected,torch=fixture();state[KEY].a[0]^=1
        with self.assertRaisesRegex(ValueError,'Live Bell-v3 signature'):
            initial_identity(shader,base.SHADER,expected,state_hash,torch)

    def test_key_shape_and_dtype_changes_are_not_excluded(self):
        for edit in ('key','shape','dtype'):
            with self.subTest(edit=edit):
                shader,state,expected,torch=fixture()
                if edit=='key':state['extra']=Tensor([0.],np.float32)
                if edit=='shape':state['material.weight']=Tensor(state['material.weight'].a.reshape(2,6))
                if edit=='dtype':state['material.weight']=Tensor(state['material.weight'].a,np.float64)
                with self.assertRaisesRegex(ValueError,'weights/buffers differ'):
                    initial_identity(shader,base.SHADER,expected,state_hash,torch)

    def test_other_configuration_change_is_rejected(self):
        shader,state,expected,torch=fixture();shader.cfg['specular_sample_num']=128
        with self.assertRaisesRegex(ValueError,'configuration identity'):
            initial_identity(shader,base.SHADER,expected,state_hash,torch)

    def test_metadata_cannot_exclude_another_tensor(self):
        shader,state,expected,torch=fixture();r=initial_identity(shader,base.SHADER,expected,state_hash,torch)
        r['shared_state_excludes'].append('material.weight')
        with self.assertRaises(ValueError):valid_record(r,expected)

    def test_training_and_all_post_initialization_checks_are_byte_identical(self):
        before,after=old.trainer_source(),new.trainer_source();compile(after,'v2 fixture','exec')
        marker="        json_new(args.output/'initial.json',initial)"
        self.assertEqual(before[before.index(marker):],after[after.index(marker):])
        self.assertNotIn('Full initial weights/buffers differ',after)
        self.assertIn('initial=acquisition.initial_identity(',after)
        self.assertIs(old.main.__globals__['m'],base)
        self.assertIs(new.main.__globals__['m'],v2)
        self.assertIs(old.Acquisition.runtime.__globals__['m'],base)
        self.assertIs(new.Acquisition.runtime.__globals__['m'],v2)


if __name__=='__main__':unittest.main()
