"""Gate 13 v2: initialization identity only; the accepted training loop is reused."""
from pathlib import Path
import signal
import sys
from types import FunctionType
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_material_geometry_gate13_v2 as m
from experiments import train_bell_material_geometry_gate13 as parent
from infrastructure.bell_material_initial_gate13_v2 import initial_identity


def trainer_source():
    code=parent.trainer_source()
    changes=[
        ("        initial=dict(state_sha256=state_hash(shader),variant='A_corrected_core_v1',seed=POLICY['seed'])\n"
         "        require(expected_initial is None or initial==expected_initial,'Full initial weights/buffers differ from the admitted anchor')",
         "        initial=acquisition.initial_identity(shader,SHADER,expected_initial,state_hash,torch)"),
        ("            require(initial==json.loads(args.arm_initial.read_text()),\n"
         "                    'Fresh arm weights or buffers differ from its accepted historical initialization')",
         "            require(initial['anchor_projection_sha256']==json.loads(args.arm_initial.read_text())['state_sha256'],\n"
         "                    'Fresh numerical weights or buffers differ from the historical anchor')")]
    for old,new in changes:
        m.require(code.count(old)==1,'Expected one exact initialization observer site');code=code.replace(old,new,1)
    return code


# Private function namespaces rebind only the versioned acquisition definition.
# The old module and its accepted functions/globals remain untouched.
class Acquisition(parent.Acquisition):
    freeze=staticmethod(m.freeze)
    runtime=FunctionType(parent.Acquisition.runtime.__code__,dict(parent.Acquisition.runtime.__globals__,m=m))

    def initial_identity(self,shader,cfg,expected,state_hash,torch):
        result=initial_identity(shader,cfg,expected,state_hash,torch,self.args.output/'initialization-witness.json')
        if self.args.phase=='K1-O1':
            m.require(result==m.read(Path('/paired/initial.json')),'Full live pair state differs before first forward')
        return result


main=FunctionType(parent.main.__code__,dict(parent.main.__globals__,m=m,Acquisition=Acquisition,trainer_source=trainer_source))

if __name__=='__main__':
    from experiments.donut_reconstructed_geometry_v1 import interrupted
    signal.signal(signal.SIGTERM,interrupted);main()
