"""Quantify image and signal fidelity under exact, fixed-ROI data consistency."""
import argparse

import numpy as np
import torch

from cuda_supplement_common import OUTPUT as PRIOR, SEEDS, hardware, image_metrics, initialise, model_for, predict, write_csv, write_json
from cuda_supplement_paired import map_reference, project, reference_events
from prepare_spectral_evidence import DATA, OUTPUT
from readout_projection import ReadoutProjection, disk_matrix
from run_spectral_paired import RECORDS, bases, event_readout, network, prefix, read_json, spatial
from run_spectral_simulation import measure
from run_transient_simulation import CONDITIONS, movies


def paired(record):
    info,points,m=spatial(record)
    protocol=read_json(OUTPUT/"paired"/record/"freeze.json")
    mean,std=protocol["normalization"]
    low,high=[np.load(DATA/"readout"/f"{record}_{s}.npy",mmap_mode="r") for s in ("low","high")]
    ref=map_reference(high[2:-2],info)
    raw=low[2:-2,m:-m,m:-m]
    matrix=disk_matrix(ref.shape[1:],points)
    layer=ReadoutProjection(matrix)
    support=np.any(matrix,axis=0).reshape(ref.shape[1:])
    r=project(ref,points)
    orig=project(raw,points)
    cal=project(map_reference(prefix(record,"high")[900:1200],info),points)
    cases=list(reference_events(r,cal))
    truth=event_readout(r,cases)
    images,events=[],[]
    black=info["low_calibration_p01"]
    scale=info["low_calibration_p99"]-black
    def score(name,seed,data):
        track=project(data,points)
        img=image_metrics(data.astype(np.float32)-black,ref-black,scale)
        roi_mse=float(np.mean((data[:,support]-ref[:,support])**2,dtype=np.float64))
        f={"record":record,"method":name,"seed":seed}
        images.append({**f,**img,"roi_pixels_psnr":10*np.log10(scale**2/roi_mse),
                       "support_ratio":support.mean(),"max_readout_delta_raw":np.abs(track-orig).max(),
                       "trace_corr":np.mean([np.corrcoef(x,y)[0,1] for x,y in zip(track.T,r.T)])})
        for (roi,t,_),x,y in zip(cases,event_readout(track,cases),truth):
            events.append({**f,"roi":roi,"frame":2352+t,"fixed_relative_error":(x-y)/y})
    score("Raw",-1,raw)
    for name,seed in bases():
        base=predict(low,mean,std,network(record,name,seed))[:,m:-m,m:-m]
        score(name,seed,base)
        score(name+"+ROI",seed,layer.rebuild(raw,base))
    folder=OUTPUT/"readout"/"paired"/record
    write_csv(folder/"images.csv",images)
    write_csv(folder/"events.csv",events)
    print("readout",record,len(cases),flush=True)


def simulated():
    reference=np.concatenate([m["noisy"] for _,_,m in movies((100,101,102))])
    mean,std=float(reference.mean()),float(reference.std())
    models={}
    for name,seed in bases():
        net=None
        if name!="Mean4":
            arch="TMASR" if name=="Wide" else name
            net=model_for(arch)
            net.load_state_dict(torch.load(PRIOR/"simulation"/arch/str(seed)/"best.pt",weights_only=True)["model"])
            net.eval()
        models[name,seed]=net
    for condition in CONDITIONS:
        images,events=[],[]
        for signal,peak,movie in movies(range(901,913),condition):
            fp=movie["footprints"].reshape(len(movie["footprints"]),-1).T
            inverse=np.linalg.pinv(np.column_stack((fp,np.ones(len(fp)))),rcond=1e-6)
            layer=ReadoutProjection(inverse[:-1])
            measure_matrix=torch.as_tensor(inverse,device="cuda",dtype=torch.float32)
            low=movie["noisy"]
            def score(name,seed,img):
                a,b=measure(img,movie,measure_matrix,{"signal":signal,"photons":peak,"noise":condition,"method":name,"seed":seed})
                images.append(a)
                events.extend(b)
            score("Raw",-1,low[2:-2])
            for (name,seed),net in models.items():
                base=predict(low,mean,std,net)
                score(name,seed,base)
                score(name+"+ROI",seed,layer.rebuild(low[2:-2],base))
        folder=OUTPUT/"readout"/"simulation"/condition
        write_csv(folder/"images.csv",images)
        write_csv(folder/"events.csv",events)
        print("readout",condition,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part",choices=("paired","simulation"))
    options=parser.parse_args()
    initialise()
    # Projection and its readout use IEEE FP32 matmul. TF32 can alter small constraints.
    torch.backends.cuda.matmul.allow_tf32=False
    write_json(OUTPUT/"readout"/f"{options.part}_protocol.json",{"hardware":hardware(),"seeds":SEEDS,
               "paired_test":[2350,3150],"simulation_seeds":list(range(901,913)),
               "design":"fixed disks or published simulation footprints; raw frame is the constraint"})
    if options.part=="paired":
        for rec in RECORDS:
            paired(rec)
    else:
        simulated()
