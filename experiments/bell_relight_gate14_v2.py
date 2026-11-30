"""Run the frozen Gate 14 entry points with the v2 capture adapter."""
from pathlib import Path
import signal
import sys
from types import FunctionType

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_relight_gate14_v2 as m


def bind(function, **replacements):
    return FunctionType(function.__code__, dict(function.__globals__, m=m, **replacements))


def main():
    if sys.argv[1:2] == ['analyze']:
        from experiments import analyze_bell_relight_gate14 as analysis
        del sys.argv[1]
        bind(analysis.main, replay=bind(analysis.replay))()
    else:
        from experiments import bell_relight_gate14 as native
        signal.signal(signal.SIGTERM, native.interrupted)
        execute = bind(native.execute, approved=bind(native.approved))
        bind(native.main, execute=execute, approved=bind(native.approved))()


if __name__ == '__main__':
    main()
