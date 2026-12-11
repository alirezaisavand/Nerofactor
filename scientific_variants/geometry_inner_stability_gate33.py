"""Change only the inner mean-hinge denominator of the pinned G loss."""
from contextlib import contextmanager
import inspect
from textwrap import dedent
from unittest.mock import patch

from infrastructure.signatures import require

DENOMINATOR = 1.001
VARIANT = 'G_inner_stability_constant_1p001_v1'
ORIGINAL = 'torch.sum(small_loss) / (torch.sum(small_loss > 1e-5) + 1e-3)'
REPLACEMENT = 'torch.sum(small_loss) / small_loss.new_tensor(INNER_DENOMINATOR)'


def transformed(source):
    source = dedent(source)
    require(source.count(ORIGINAL)==1,'Detached authoritative inner stability reduction')
    return source.replace(ORIGINAL,REPLACEMENT,1)


@contextmanager
def selected(loss_module):
    loss = loss_module.InitSDFRegLoss
    original = loss.__call__
    source = transformed(inspect.getsource(original))
    namespace = dict(original.__globals__,INNER_DENOMINATOR=DENOMINATOR)
    exec(compile(source,__file__,'exec'),namespace)
    with patch.object(loss,'__call__',namespace['__call__']):
        yield
