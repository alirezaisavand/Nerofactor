"""Reuse the Cat v4 loop with the verified azimuth-randomized admission only."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import re
import signal
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import cat_confirmation_gate18_v5 as m
from experiments import cat_confirmation_gate18_v3 as archived
from experiments import cat_confirmation_gate18_v4 as previous
from experiments.donut_reconstructed_geometry_v1 import interrupted


def bind(function, **bindings):
    return archived.bind(function, m=m, **bindings)


def overlay(function, edits, **bindings):
    return archived.overlay(function, edits, m=m, **bindings)


def verify_witness(witness, policy):
    hashes = witness['diffuse_direction_sha256']
    m.require(witness['policy'] == policy and witness['RNG_and_modes_restored'] is True
              and len(hashes) == len(policy['seed_diffuse']) == len(set(hashes))
              and all(re.fullmatch('[0-9a-f]{64}', value) for value in hashes),
              'Cat azimuth-randomized admission witness differs')


class Acquisition(previous.Acquisition):
    freeze = staticmethod(m.freeze)
    ADMISSION = m.PROTOCOL + '-archived-reference'
    runtime = bind(previous.Acquisition.runtime, admitted_reference=previous.admitted_reference)

    def __init__(self, f, p, args):
        super().__init__(f, p, args)
        self.diffuse_hashes = []

    @contextmanager
    def compatibility_diffuse(self, shader, draw, torch):
        policy = self.f['compatibility_diffuse']
        original_diffuse = shader.sample_diffuse_directions
        m.require(draw == len(self.diffuse_hashes) < len(policy['seed_diffuse'])
                  and 'sample_diffuse_directions' not in vars(shader), 'Cat diffuse admission scope differs')

        def rotated(normals, is_train):
            m.require(len(self.diffuse_hashes) == draw and not is_train and shader.cfg['random_azimuth'],
                      'Cat diffuse admission sampler call differs')
            with torch.random.fork_rng(devices=[0]):
                torch.cuda.manual_seed(policy['seed_diffuse'][draw])
                samples = original_diffuse(normals, True)
            m.require(samples.shape == (len(policy['pixels']), policy['diffuse_samples'], 3),
                      'Cat diffuse admission direction count differs')
            self.diffuse_hashes.append(sha256(samples.cpu().numpy().tobytes()).hexdigest())
            return samples

        shader.sample_diffuse_directions = rotated
        try:
            yield
        finally:
            del shader.sample_diffuse_directions
        m.require(len(self.diffuse_hashes) == draw + 1, 'Cat diffuse admission did not sample the panel')

    def compatibility_witness(self, scope, pixels):
        policy = self.f['compatibility_diffuse']
        m.require(pixels.tolist() == policy['pixels'], 'Cat diffuse admission pixel inventory differs')
        witness = dict(policy=policy, diffuse_direction_sha256=self.diffuse_hashes,
                       RNG_and_modes_restored=scope['RNG_and_modes_restored'])
        verify_witness(witness, policy)
        return witness


def train_arm():
    train = bind(archived.train_arm, overlay=overlay, Acquisition=Acquisition)()
    return bind(train, trainer_source=m.trainer_source)


def verify_training():
    verify = bind(archived.verify_training, overlay=overlay)()

    def checked(f, args, p, batch, arm, proof):
        receipt, history = verify(f, args, p, batch, arm, proof)
        verify_witness(receipt['compatibility_diffuse'], f['compatibility_diffuse'])
        return receipt, history

    return checked


verify_held = bind(archived.verify_held, overlay=overlay)
analyze = bind(archived.analyze, overlay=overlay, admitted_reference=previous.admitted_reference,
               verify_training=verify_training, verify_held=verify_held)
main = overlay(archived.main, (
    ("'Exact separate Cat v3 approval required'", "'Exact separate Cat v5 approval required'"),
    ("'Fresh Cat v3 output required'", "'Fresh Cat v5 output required'"),
    ("'Foreign Cat v3 batch'", "'Foreign Cat v5 batch'"),
    ("f'Cat Gate 18 v3 {args.phase} completed'", "f'Cat Gate 18 v5 {args.phase} completed'"),
), bind=bind, train_arm=train_arm, verify_training=verify_training, verify_held=verify_held,
   analyze=analyze, admitted_reference=previous.admitted_reference)


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    main()
