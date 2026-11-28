"""Run the unchanged Gate 13 file-only analysis with the v2 identity verifier."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks import bell_material_geometry_gate13_v2 as m


def main():
    source=(m.ROOT/'experiments/analyze_bell_material_geometry_gate13.py').read_text()
    old='from benchmarks import bell_material_geometry_gate13 as m'
    m.require(source.count(old)==1,'Expected one accepted analyzer acquisition import')
    code=source.replace(old,'from benchmarks import bell_material_geometry_gate13_v2 as m',1)
    exec(compile(code,'bell-material-gate13-v2-file-only','exec'),dict(__name__='__main__',__file__=__file__))


if __name__=='__main__':main()
