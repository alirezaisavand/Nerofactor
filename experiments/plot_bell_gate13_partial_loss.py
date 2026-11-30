"""Plot saved Gate 13 timeout losses with the original Charbonnier floor."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from benchmarks import bell_material_geometry_gate13_v2 as m


def main():
    root=Path(m.read(m.ROOT/m.FREEZE)['host_output'])
    history=[json.loads(s) for s in (root/'K1-Oracle/training.jsonl').read_text().splitlines()]
    out=m.ROOT/'docs/results/publication_gate13/timeout-v2'
    summary=m.read(out/'summary.json');steps=summary['saved_states']
    x=np.array([r['completed_updates'] for r in history]);loss=np.array([r['RGB_loss'] for r in history])
    floor=np.sqrt(.001)  # Pinned NeROMaterialRenderer.compute_rgb_loss, not epsilon squared.
    m.require((loss>=floor).all(),'Saved loss below original Charbonnier floor')
    fig,ax=plt.subplots(1,3,figsize=(12,3.7),constrained_layout=True)
    ax[0].plot(x[::20],loss[::20],lw=.8,label='Saved training loss')
    ax[0].axhline(floor,color='gray',ls='--',label=r'Floor $\sqrt{0.001}$')
    ax[0].set_title('Raw Charbonnier');ax[0].legend(fontsize=8)
    ax[1].plot(x[::20],(loss-floor)[::20],lw=.8);ax[1].set_yscale('log');ax[1].set_title('Loss above mathematical floor')
    for split,style in [('fitting','-'),('validation',':'),('held_out','--')]:
        ax[2].plot(steps,[summary['metrics'][str(s)][split]['linear_RGB_RMSE'] for s in steps],style+'o',label=split)
    ax[2].set_yscale('log');ax[2].set_title('Saved-state linear RGB RMSE');ax[2].legend(fontsize=8)
    for a in ax:a.set_xlabel('Oracle updates (partial)');a.grid(alpha=.2)
    fig.suptitle('Gate 13 v2: timeout at 6210; neither 10k endpoint nor O1 available',fontsize=11)
    fig.savefig(out/'loss-floor-aware.png',dpi=220);fig.savefig(out/'loss-floor-aware.pdf');plt.close(fig)


if __name__=='__main__':main()
