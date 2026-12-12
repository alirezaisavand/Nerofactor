"""Compare archived Bear validation JPEGs without querying a model or mesh."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from benchmarks.bell_nero_gate29 import check, item, read, write
from experiments.bear_full_endpoint_gate34 import ROOT, plan, digest, FREEZE

STEPS=(50000,100000,125000,150000,200000,250000,300000)
SIZE=(192,256)  # width, height of each saved tile
GATE31='Gate 31 · camera 1484'
CROPS={GATE31:(75,132,165,224),'historic':(59,123,190,213)}
FLOORS={GATE31:(91,150,140,189),'historic':(85,147,160,184)}
HISTORY=ROOT/'docs/results/publication_gate31/historical-geometry-loss-audit/historical-inventory.json'
EXECUTION=ROOT/'docs/results/publication_gate31/geometry-v2/execution-manifest.json'


def tile(im,col,row):
    w,h=SIZE
    return np.array(im.crop((col*w,row*h,(col+1)*w,(row+1)*h)))


def frame(path,authenticated):
    with Image.open(path) as im:
        if im.mode!='RGB' or im.width not in (576,768) or im.height % SIZE[1] or im.height < 1024:
            raise ValueError(f'Unexpected preview layout {path}: {im.mode} {im.size}')
        if authenticated and im.size!=(768,1280):
            raise ValueError(f'Unexpected Gate 31 preview layout {path}')
        normal=tile(im,2,0)
        observed=tile(im,0,0)
        opacity=tile(im,0,4).astype(np.float64).mean(axis=2)/255 if authenticated else None
    return dict(normal=normal,observed=observed,opacity=opacity)


def cut(z,box):
    x0,y0,x1,y1=box
    return z[y0:y1,x0:x1]


def quantiles(values):
    return dict(count=int(len(values)),p50_p95=np.quantile(values,[.5,.95]).tolist() if len(values) else None)


def contrast(a,b,box,authenticated):
    aa,bb=[cut(v['normal'],box).astype(np.float64) for v in (a,b)]
    na,nb=[n*(2/255)-1 for n in (aa,bb)]
    lena,lenb=[np.linalg.norm(n,axis=-1) for n in (na,nb)]
    first,last=[np.max(n,axis=-1)>32 for n in (aa,bb)]
    if authenticated:
        first &= cut(a['opacity'],box)>=.5
        last &= cut(b['opacity'],box)>=.5
    common=first&last
    whole=aa-bb
    eligible=common & (lena>=.85) & (lena<=1.15) & (lenb>=.85) & (lenb<=1.15)
    d=dict(common_normal_support=int(common.sum()), union_normal_support=int((first|last).sum()),
           only_first=int((first&~last).sum()),only_second=int((last&~first).sum()),
           display_code_RMSE_255=float(np.sqrt(np.mean(whole[common]**2))) if common.any() else None)
    if authenticated:
        dot=np.sum(na[eligible]*nb[eligible],axis=-1)/(lena[eligible]*lenb[eligible])
        d['decoded_direction_change_degrees']=quantiles(np.degrees(np.arccos(np.clip(dot,-1,1))))
    return d


def draw_sheet(out,series,auth_names,mode,admitted):
    steps=STEPS
    rows=list(series)
    w,h=(180,157) if mode=='tray' else (112,150)
    left=237
    canvas=Image.new('RGB',(left+len(steps)*(w+5),34+len(rows)*(h+8)),'#f7f8fa')
    draw=ImageDraw.Draw(canvas)
    for i,step in enumerate(steps):
        draw.text((left+i*(w+5)+4,10),f'{step//1000}k',fill='#172132')
    for j,key in enumerate(rows):
        y=34+j*(h+8)
        draw.text((6,y+11),key.replace(' · ',' / '),fill='#172132')
        if mode in ('opacity','support'):
            draw.text((6,y+31),'JPEG fg_acc' if mode=='opacity' else 'Mask comparison, 0.5 cutoff',fill='#172132')
        for i,s in enumerate(steps):
            x=left+i*(w+5)
            if s not in series[key]:
                draw.text((x+12,y+16),'Unavailable',fill='#515763')
                continue
            r=series[key][s]
            if mode=='opacity':
                z=np.uint8(np.round(r['opacity']*255))
            elif mode=='support':
                hit=r['opacity']>=.5
                z=np.zeros((*hit.shape,3),dtype=np.uint8)
                z[hit&admitted]=(222,226,226)
                z[hit&~admitted]=(223,132,36)
                z[~hit&admitted]=(70,142,195)
            else:
                z=r['normal']
                if mode=='tray':
                    z=cut(z,CROPS[GATE31 if key in auth_names else 'historic'])
            tile_image=Image.fromarray(z)
            tile_image.thumbnail((w,h), Image.Resampling.NEAREST)
            if mode=='tray':
                scale=min(w/tile_image.width,h/tile_image.height)
                tile_image=tile_image.resize((int(tile_image.width*scale),int(tile_image.height*scale)),Image.Resampling.NEAREST)
            canvas.paste(tile_image,(x+(w-tile_image.width)//2,y))
    canvas.save(out,quality=91,subsampling=0,optimize=True)


def analyze(out):
    manifest=read(EXECUTION)
    history=read(HISTORY)
    base=Path(manifest['native_root'])
    native_dir=base/'geometry_train/workspace/data/train_vis/bear_shape-val'
    paths={GATE31:native_dir}
    labels={'initSDF3_mask0.3to1_0to30k':'InitSDF3, later mask', 'mask_0.1to0.3_0to5k':'Weak early mask label',
            'occ0.01to1_curv0.001_opacity0.01':'Occlusion ramp label', 'occ1_curv0.01_opacity':'Occ1 / curv .01 label',
            'with_opacity_curv_occ0.01':'With opacity / curv', 'without_opacity_curv_occ0.01':'Without opacity / curv'}
    for key,label in labels.items():
        preview=history['labelled_directory_pairs'][key]['preview']
        paths[label]=check(Path(preview['path']),{k:preview[k] for k in ('bytes','sha256')}).parent
    archives=Path('/home/isavand/nero/Results/train_vis')
    paths.update({'Unlabelled 229k sequence':archives/'bear_shape-val',
                  'Unlabelled 176k sequence':archives/']/bear_shape-val'})
    p=history['archived_final_results']['preview']
    paths['Archived final sequence']=check(Path(p['path']),{k:p[k] for k in ('bytes','sha256')}).parent
    study=plan(digest(ROOT/FREEZE))
    maskkey='validation/mask/1484.png'
    mask=check(Path(study['acquisition_root'])/maskkey,study['acquisition_files'][maskkey])
    with Image.open(mask) as im:
        z=np.asarray(im,dtype=np.uint8)
    admitted=(z.reshape(SIZE[1],4,SIZE[0],4)==255).sum(axis=(1,3))>=8
    records={}
    frames={}
    for key,path in paths.items():
        is_gate31=key==GATE31
        frame_rows={}
        file_rows={}
        for step in STEPS:
            p=path/f'{step-1}-index-0.jpg'
            if not is_gate31 and not p.is_file():
                file_rows[str(step)]=None
                continue
            identity=manifest['native_artifacts'][p.relative_to(base).as_posix()] if is_gate31 else item(p)
            frame_rows[step]=frame(check(p,identity),is_gate31)
            file_rows[str(step)]=dict(path=str(p),**identity)
        frames[key]=frame_rows
        pairs={}
        scope=GATE31 if is_gate31 else 'historic'
        boxes=dict(full=(0,0,*SIZE),tray=CROPS[scope],floor_window=FLOORS[scope])
        for first,last in dict.fromkeys([*zip(STEPS,STEPS[1:]),(50000,150000),(150000,300000)]):
            if first in frame_rows and last in frame_rows:
                a,b=frame_rows[first],frame_rows[last]
                pairs[f'{first}-{last}']={label:contrast(a,b,box,is_gate31) for label,box in boxes.items()}
                pairs[f'{first}-{last}']['observed_code_RMSE_255']=float(np.sqrt(
                        np.mean((a['observed'].astype(float)-b['observed'])**2)))
        op={}
        if is_gate31:
            reference=frame_rows[300000]['opacity']>=.5
            for step,d in frame_rows.items():
                a=d['opacity']
                hit=a>=.5
                op[str(step)]=dict(area=int(hit.sum()),foreground=int(admitted.sum()),
                    missing=int((admitted&~hit).sum()),excess=int((~admitted&hit).sum()),
                    overlap_300k=float((hit&reference).sum()/(hit|reference).sum()),
                    foreground_mean=float(a[admitted].mean()),background_mean=float(a[~admitted].mean()),
                    tray_mean=float(cut(a,CROPS[GATE31]).mean()))
        records[key]=dict(files=file_rows,pairs=pairs,opacity=op)
    out.mkdir(parents=True,exist_ok=True)
    for mode in ('normal','tray','opacity','support'):
        series={GATE31:frames[GATE31]} if mode in ('opacity','support') else frames
        draw_sheet(out/f'{mode}-contact.jpg',series,{GATE31},mode,admitted)
    write(out/'preview-metrics.json',dict(execution_manifest=item(EXECUTION),history_inventory=item(HISTORY),
        published_mask=item(mask),steps=list(STEPS),tile_size=list(SIZE),preview_crops=CROPS,
        floor_windows=FLOORS,records=records))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output',type=Path)
    analyze(parser.parse_args().output)
