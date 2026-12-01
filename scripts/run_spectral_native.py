"""Compare official third-party networks on the same optical reference frames."""
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from cuda_supplement_common import OUTPUT as PRIOR, ROOT, atomic_checkpoint, hardware, image_metrics, initialise, predict, seed_run, write_csv, write_json
from cuda_supplement_paired import event_scores, map_reference, project, reference_events
from evaluate_native_external import native_prediction
from prepare_spectral_evidence import DATA, OUTPUT
from run_cuda_supplement_paired import run_fast
from run_spectral_paired import RECORDS, event_readout, network, prefix, read_json, spatial
from run_spectral_windows import MatchedCentres, architecture
from spectral_innovation import gain_map, reconstruct

STEPS=2048
T,H=48,96


def coordinates(shape,count,rng):
    frames,height,width=shape
    items=[]
    for _ in range(count):
        t=int(rng.integers(0,frames-2*T+1))
        y=int(rng.integers(0,height-H+1))
        x=int(rng.integers(0,width-H+1))
        items.append(dict(init_s=t,end_s=t+2*T,init_h=y,end_h=y+H,init_w=x,end_w=x+H))
    return items


def deepcad(record,early,out,scaled):
    sys.path.insert(0,str(ROOT/".external_methods/DeepCAD-RT/DeepCAD_RT_pytorch"))
    from deepcad.data_process import trainset
    from deepcad.network import Network_3D_Unet
    seed_run(0)
    model=Network_3D_Unet(f_maps=16).cuda().to(memory_format=torch.channels_last_3d)
    label="DeepCAD-RT-scaled" if scaled else "DeepCAD-RT"
    path=out/label/"best.pt"
    scale=float(early[:900].std()) if scaled else 1.
    if (path.parent/"training.json").exists():
        model.load_state_dict(torch.load(path,weights_only=True)["model"])
        return model.eval(),scale
    path.parent.mkdir(parents=True,exist_ok=True)
    train=np.asarray(early[:900],dtype=np.float32)
    mean=float(train.mean(dtype=np.float64))
    train-=mean
    train/=scale
    val=(early[900:1200].astype(np.float32)-mean)/scale
    coords=coordinates(train.shape,STEPS,np.random.default_rng(2051))
    dataset=trainset(list(range(STEPS)),dict(enumerate(coords)),[train],[0]*STEPS)
    val_coords=coordinates(val.shape,8,np.random.default_rng(7602))
    fixed=[]
    for c in val_coords:
        block=val[c["init_s"]:c["end_s"],c["init_h"]:c["end_h"],c["init_w"]:c["end_w"]]
        fixed.append(tuple(torch.tensor(np.ascontiguousarray(z),device="cuda")[None,None] for z in (block[::2],block[1::2])))
    opt=torch.optim.Adam(model.parameters(),lr=5e-5,betas=(.5,.999))
    scaler=torch.amp.GradScaler("cuda")
    log=[]
    best=float("inf")
    start=time.perf_counter()
    for i in range(STEPS):
        model.train()
        a,b=dataset[i]
        a,b=a[None].cuda(),b[None].cuda()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.float16):
            p=model(a)
        loss=.5*F.l1_loss(p.float(),b)+.5*F.mse_loss(p.float(),b)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if (i+1)%512==0:
            model.eval()
            with torch.inference_mode():
                losses=[]
                for x,y in fixed:
                    with torch.autocast("cuda",dtype=torch.float16):
                        v=model(x).float()
                    losses.append(float((F.l1_loss(v,y)+F.mse_loss(v,y))/2))
            value=np.mean(losses)
            log.append({"step":i+1,"native_validation_loss":value})
            if value<best:
                best=value
                atomic_checkpoint(path,{"model":model.state_dict(),"step":i+1})
            print(label,record,i+1,value,flush=True)
    saved=torch.load(path,weights_only=True)
    model.load_state_dict(saved["model"])
    write_csv(path.parent/"validation.csv",log)
    write_json(path.parent/"training.json",{"hardware":hardware(),"seed":0,"steps":STEPS,"best_step":saved["step"],
               "patch_txy":[T,H,H],"training_mean":mean,"scale_factor":scale,"validation_coords":val_coords,"seconds":time.perf_counter()-start,
               "pairing":"upstream odd/even trainset and random transform","upstream":"https://github.com/cabooster/DeepCAD-RT",
               "inference":"FP32 original 150x150x150 tiles and multiplicative intensity correction"})
    return model.eval(),scale


def run(record, notebook=False):
    out=OUTPUT/("native_notebook" if notebook else "native")/record
    if (out/"images.csv").exists():
        return
    early=prefix(record,"low")
    low,high=[np.load(DATA/"paired"/f"{record}_{s}.npy",mmap_mode="r") for s in ("low","high")]
    info,points,m=spatial(record)
    ref=map_reference(high[75:-75],info)
    rt=project(ref,points)
    cal=project(map_reference(prefix(record,"high")[900:1200],info),points)
    cases=list(reference_events(rt,cal))
    truth=event_readout(rt,cases)
    images,events=[],[]
    black=info["low_calibration_p01"]
    scale=info["low_calibration_p99"]-black
    def score(name,p):
        track=project(p,points)
        field={"recording":record,"method":name,"seed":0}
        images.append({**field,**image_metrics(p.astype(np.float32)-black,ref-black,scale),"centres":len(p),
                       "roi_corr":np.mean([np.corrcoef(x,y)[0,1] for x,y in zip(track.T,rt.T)])})
        rows=event_scores(track,rt,cases,field,4875)
        for row,x,y in zip(rows,event_readout(track,cases),truth):
            row["fixed_relative_error"]=(x-y)/y
        events.extend(rows)
    if notebook:
        from train_deepcad_reference import notebook_fit
        model=notebook_fit(record,early,out/"DeepCAD-RT-notebook")
        p=native_prediction(SimpleNamespace(model=model,method="DeepCAD-RT"),low.astype(np.float32),record,"test")
        score("DeepCAD-RT-notebook",p[75:-75,m:-m,m:-m])
        write_csv(out/"images.csv",images)
        write_csv(out/"events.csv",events)
        print("native notebook",record,len(cases),"events",flush=True)
        return
    mean,std=float(early[:100].mean()),float(early[:100].std())
    score("Raw",low[75:-75,m:-m,m:-m])
    for name in ("Mean4","Wide","FullRes"):
        full=predict(low,mean,std,network(record,name,0))
        base=full[73:-73,m:-m,m:-m]
        score(name,base)
        if name=="Wide":
            f=read_json(OUTPUT/"paired"/record/"freeze.json")["fits"]["Wide:0"]
            score("Wide+colored",reconstruct(low[75:-75,m:-m,m:-m],base,gain_map(base.shape[1:],f,"colored")))
        del full,base
    model=architecture("TMASR",30)
    model.load_state_dict(torch.load(OUTPUT/"windows"/record/"training/w30/TMASR/0/best.pt",weights_only=True)["model"])
    with torch.inference_mode():
        batch=MatchedCentres(low,mean,std,30)
        pred=np.concatenate([(model.eval()(x)[:,0]*std+mean).cpu().numpy() for x,_ in batch.batches()])
        score("TMASR-w30",pred[45:-45,m:-m,m:-m])
    del model,pred,batch
    # Output paths for the original three refer to existing RTX 5070 Ti weights.
    previous=PRIOR/"paired"/record if record!="fly_01" else out
    previous.mkdir(parents=True,exist_ok=True)
    fast=run_fast(early,previous,low)
    score("FAST",fast[73:-73,m:-m,m:-m])
    del fast
    for scaled,label in ((False,"DeepCAD-RT"),(True,"DeepCAD-RT-scaled")):
        model,factor=deepcad(record,early,out,scaled)
        native=native_prediction(SimpleNamespace(model=model,method="DeepCAD-RT"),low.astype(np.float32)/factor,record,"test")
        score(label,native[75:-75,m:-m,m:-m]*factor)
        del native,model
    write_csv(out/"images.csv",images)
    write_csv(out/"events.csv",events)
    print("native",record,len(cases),"events",flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook",action="store_true")
    args=parser.parse_args()
    initialise()
    for recording in RECORDS:
        run(recording,args.notebook)
