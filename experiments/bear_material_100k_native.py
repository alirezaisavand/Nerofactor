"""Native bindings for the hash-bound Bear material replay and suffix."""
from contextlib import contextmanager
from hashlib import sha256
import inspect
import json
from pathlib import Path
from random import getstate
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from benchmarks.bell_nero_gate29 import check, item, read
from experiments import bear_gate31 as lifecycle
from experiments import bear_gate31_native as original
from experiments import prepare_bear_material_100k as resume
from experiments.bell_tensor_gate16_v2 import replace
from infrastructure.g_checkpoint import load_checked
from infrastructure.signatures import require

FIT_PHASES = ('replay', 'continuation')
ARCHIVE = Path('/inputs/parent.pth')
PUBLIC = Path('/inputs/admission')


@contextmanager
def checkpoint_window(torch, folder, endpoints, parent, receipt):
    """Expose only one authenticated archive and this worker's own saves."""
    save, load = torch.save, torch.load
    permitted = {folder/f'checkpoint-{s:05d}.pth' for s in endpoints}
    pending = {}
    receipt.update(checkpoint_loads=0, archived_checkpoint_loads=0, checkpoint_reads=[])

    def save_local(value, path, *args, **kwargs):
        require(path in permitted and path not in pending and not path.exists(),
                'Unexpected Bear material checkpoint write')
        save(value, path, *args, **kwargs)
        pending[path] = item(path)

    def verified_read(path, identity, role):
        check(path, identity)
        with patch.object(torch, 'load', load):
            value = load_checked(path, identity['sha256'], torch, trusted=True)
        receipt['checkpoint_reads'].append(dict(role=role, file=identity))
        return value

    def restore_archive():
        require(receipt['archived_checkpoint_loads']==0 and not pending,
                'Bear material archive read window already used')
        receipt['archived_checkpoint_loads'] += 1
        return verified_read(ARCHIVE, parent, 'archive')

    def load_local(path, *, map_location):
        require(map_location=='cpu' and receipt['archived_checkpoint_loads']==1 and path in pending,
                'Unauthorized Bear owned checkpoint read')
        receipt['checkpoint_loads'] += 1
        return verified_read(path, pending.pop(path), 'roundtrip')

    with patch.object(torch, 'save', save_local), patch.object(torch, 'load', load_local):
        yield restore_archive
    require(receipt['archived_checkpoint_loads']==1 and not pending
            and receipt['checkpoint_loads']==len(endpoints), 'Incomplete checkpoint read inventory')


def admit(f, args, root):
    expected = f['archived_compatibility']
    require({p.name for p in root.iterdir()}==set(expected), 'Foreign compatibility file in Bear worker')
    for name, identity in expected.items():
        check(root/name, identity)
    value = read(check(root/'admission.json', read(root/'identity.json')))
    require(all(value[k]==v for k,v in f['archived_identity'].items())
            and value['phase']=='compatibility' and value['gate']['passed']
            and value['gate']['precision_adequate'] and value['handoff']==f['parent']['handoff']
            and value['work']==original.compatibility_work(f), 'Detached archived Bear compatibility')
    return value


class Continuation:
    """Shared restoration hooks for the replay and conditional suffix."""
    def configure(self, receipt):
        self.receipt = receipt
        cfg = self.f['extension'][self.args.worker]
        self.first, self.end = cfg['iterations']
        self.endpoints = tuple(cfg.get('endpoints', ()))
        self.illumination_directions = 0
        self.metadata = self.f['boundary']
        self.restore_archive = None

    def positions(self, values):
        return resume.SuffixPositions(values, self.args.output, self.first, self.end)

    def tapes(self, offset):
        cls = resume.suffix_sampling_class(self.first, self.end, hash_steps=[s-1 for s in self.endpoints])
        return cls(self.args.output, offset)

    def restore(self, shader, optimizer, sample_rng, torch, report):
        from experiments.bell_neural_material_e16 import state_hash
        from experiments.bell_material_100k import check_replay_admission

        if self.args.worker=='continuation':
            check_replay_admission(self.f, self.args, Path('/inputs/replay-admission.json'))
        self.check_learned_dispatch(shader)
        require(all(module.training for module in shader.modules()), 'Original Bear train modes changed')
        payload = self.restore_archive()
        step = str(self.first)
        expected_rng = (self.metadata['replay_witnesses']['checkpoint_cuda_sha256']
                        if self.args.worker=='replay' else self.metadata['final_cuda_sha256'])
        order, cursor = resume.restore_payload(payload, self.metadata['checkpoint_protocol'][step],
                                               shader, optimizer, sample_rng, torch,
                                               expected_rng=expected_rng, previous_lr=self.metadata['saved_LR'][step])
        light = dict(outer_sha256=state_hash(shader.outer_light), inner_sha256=state_hash(shader.inner_light))
        require(light['outer_sha256']==self.metadata['outer_light_hashes'][step]
                and light['inner_sha256']==self.f['parent_inner_sha256'], 'Archived Bear light state changed')
        self.check_learned_dispatch(shader)
        self.py_state, self.np_state = getstate(), np.random.get_state()
        self.cpu_state = torch.get_rng_state()
        report['restoration'] = dict(step=self.first, checkpoint=self.receipt['checkpoint_reads'][0]['file'],
                                     cursor=cursor, cuda_rng_sha256=expected_rng, **light)
        return order, cursor

    def verify_training_rng(self, torch):
        now = np.random.get_state()
        require(getstate()==self.py_state and now[0]==self.np_state[0] and now[2:]==self.np_state[2:]
                and np.array_equal(now[1],self.np_state[1]) and torch.equal(torch.get_rng_state(),self.cpu_state),
                'Unexpected Python, NumPy global or CPU Torch RNG use during Bear continuation')
        self.receipt['non_cuda_RNG_unchanged'] = True

    def charge_illumination(self, points):
        self.illumination_directions += points
        require(self.illumination_directions<=self.f['extension'][self.args.worker].get('illum_grid_directions_max',0),
                'Bear illumination map work cap')

    def save_light_witness(self, step, destination, shader, optimizer, state_hash, report):
        super().save_light_witness(step, destination, shader, optimizer, state_hash, report)
        if step==resume.END:
            self.save_npz(destination/'outer-light-state.npz',
                          **{k:p.detach().cpu().numpy() for k,p in shader.outer_light.state_dict().items()})


def fit_source():
    return replace(inspect.getsource(original.material), (
        ('    from experiments.train_bell_dense_known_l2_v1 import RecordedPositions\n',''),
        ('    from experiments.train_bell_tensor_gate16 import TensorSamplingAudit\n',''),
        ("    work=m.work({'validation':count})", """    args.worker=args.phase
    cap=f['extension'][args.worker]['cap']
    work={k:v for k,v in cap.items() if k not in ('optimizer_updates','fitting_observations')}"""),
        ("    receipt=admission(f,args,public)", "    receipt=admit(f,args,public)"),
        ("validate_runtime((HANDOFF,public,Path('/inputs/initial'),args.authorization))",
         """validate_runtime((HANDOFF,public,Path('/inputs/initial'),args.authorization,ARCHIVE))
    if args.worker=='continuation':
        validate_runtime((Path('/inputs/replay-admission.json'),))"""),
        ('class Acquisition(base.Acquisition):','class Acquisition(Continuation, base.Acquisition):'),
        ("            self.storage=OutputBytes(args.output,f['resources']['native_output_bytes'])",
         """            self.storage=OutputBytes(args.output,f['resources']['native_output_bytes'])
            self.configure(r)"""),
        ("""            if 'parent' in f:
                from experiments.bear_gate31_material_continuation import authorization
            else:
                from experiments.bear_gate31 import authorization
            exact=authorization(f,args.commit,args.freeze_sha256)""",
         """            from experiments.bear_material_100k import authorization
            exact=authorization(f,args.commit,args.freeze_sha256)"""),
        ("self.record.verify(a['index_sha256'])",
         "self.record.verify(f['extension'][args.worker]['photometric_index_sha256'])"),
        ("self.record=RecordedPositions(pool['position'],args.output)",
         "self.record=self.positions(pool['position'])"),
        ("self.sampling=TensorSamplingAudit(args.output,recipe['representation']['training_tape_seed_offset'])",
         "self.sampling=self.tapes(recipe['representation']['training_tape_seed_offset'])"),
        ("""            if 'parent' in f:
                from experiments.bear_gate31_material_continuation import plan
                return plan(path,sha)
            from experiments.bear_gate31 import plan
            return plan(sha)""",
         """            from experiments.bear_material_100k import plan
            return plan(path,sha)"""),
        ("""    r['checkpoint_loads']=0
    with roundtrips(torch,args.output,r):
        ns['train'](args,acquisition=Acquisition())""",
         """    acquisition=Acquisition()
    with checkpoint_window(torch,args.output,acquisition.endpoints,
                           f['extension'][args.worker]['archived_identity'],r) as load:
        acquisition.restore_archive=load
        ns['train'](args,acquisition=acquisition)
    r['illumination_directions']=acquisition.illumination_directions
    require(r['illumination_directions']==f['extension'][args.worker].get('illum_grid_directions_max',0),
            'Incomplete Bear illumination direction inventory')"""),
        ("endpoint['optimizer_returns']==10000",
         "endpoint['optimizer_returns']==acquisition.end-acquisition.first"),
        ("r.update(material_receipt=item(args.output/'recovery.json'),exact_material_work=work,backend=endpoint['backend'],",
         """r.update(material_receipt=item(args.output/'recovery.json'),exact_material_work=dict(
        work,optimizer_updates=endpoint['optimizer_returns'],fitting_observations=512*endpoint['optimizer_returns']),
        backend=endpoint['backend'],"""),
    ))


def held_source():
    return replace(inspect.getsource(original.held), (
        ("identity(f,args,'material')","identity(f,args,'continuation')"),
        ("train['work']==f['exact_material_work']", "train['work']==f['extension']['continuation']['cap']"),
    ))


def held_restore_source():
    return replace(inspect.getsource(original.restore_material), (
        ("rec['optimizer_returns']==10000","rec['optimizer_returns']==90000"),
        ("root/'checkpoint-10000.pth',rec['outputs']['checkpoint-10000.pth']",
         "root/'checkpoint-100000.pth',rec['outputs']['checkpoint-100000.pth']"),
        ("cp['completed_updates']==10000","cp['completed_updates']==100000"),
        ("light['step']==10000","light['step']==100000"),
    ))


def lifecycle_source():
    return replace(inspect.getsource(lifecycle.native), (
        ('    from experiments import bear_gate31_native as execution\n',''),
        ("work=f['work'].get('A_train' if active=='material' and 'parent' in f else active,{})",
         "work=f['phase_work'][active]"),
        ("elif active!='material':","elif active=='held':"),
        ("elif active=='material':","elif active in FIT_PHASES:"),
        ("if active!='material':","if active=='held':"),
    ))


def generated():
    return dict(trainer_source=resume.trainer_source(), fit=fit_source(), held=held_source(),
                held_restore=held_restore_source(), lifecycle=lifecycle_source())


def native(f, args, approval):
    """Reuse Gate 31 runtime, budgets, native receipts and cleanup in a private namespace."""
    sources = generated()
    require({k:sha256(v.encode()).hexdigest() for k,v in sources.items()}==f['generated_trainer_SHA256'],
            'Detached Bear continuation dispatch')
    native_ns = dict(vars(original), Continuation=Continuation, admit=admit, checkpoint_window=checkpoint_window,
                     ARCHIVE=ARCHIVE, material_train=resume.trainer_source)
    for key in ('fit','held_restore','held'):
        exec(compile(sources[key], 'bear-100k-'+key, 'exec'), native_ns)
    handlers = SimpleNamespace(HANDOFF=original.HANDOFF, material=native_ns['material'],
                               held=native_ns['held'], material_train=resume.trainer_source)
    if args.phase in FIT_PHASES:
        counts={k:v for k,v in f['phase_work'][args.phase].items()
                if k not in ('optimizer_updates','fitting_observations')}
        f=dict(f, work=dict(f['work'], A_train=counts), exact_material_work=counts,
               resources=dict(f['resources'], material_inner_seconds=f['resources'][args.phase+'_inner_seconds']))
    life_ns = dict(vars(lifecycle), execution=handlers, FIT_PHASES=FIT_PHASES)
    exec(compile(sources['lifecycle'],'bear-100k-lifecycle','exec'),life_ns)
    life_ns['native'](f,args,authorize=approval)
