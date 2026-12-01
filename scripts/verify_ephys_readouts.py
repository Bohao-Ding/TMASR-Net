"""Check preservation of both recorded cellular and neuropil readouts in output pixels."""
import numpy as np
import h5py
import torch
from scipy.stats import rankdata

from cuda_supplement_common import initialise, model_for, predict, write_csv
from prepare_spectral_evidence import DATA, OUTPUT
from readout_projection import ReadoutProjection
from run_spectral_ephys import responses, windows
from run_spectral_paired import read_json


def verify(asset):
    subject=asset["subject"]
    folder=OUTPUT/"ephys"/subject
    spec=read_json(folder/"freeze.json")
    model=model_for("TMASR")
    model.load_state_dict(torch.load(folder/"training/Wide/best.pt",weights_only=True)["model"])
    model.eval()
    mean,std=spec["normalization"]
    with np.load(folder/"traces.npz") as archive:
        native=archive["Raw"]
        time=archive["time"]
        ap=archive["spike_times"]
    from pathlib import Path
    with h5py.File(DATA/"dandi"/Path(asset["path"]).name,"r",rdcc_nbytes=160*1024**2) as f:
        sweep=spec["sweep"]
        segment=f[f"processing/ophys of movie {sweep}/ImageSegmentation/MovieSegmentation"]
        r=spec["recorded_roi"]
        masks=np.stack([segment[name][r].astype(np.float64).ravel() for name in ("image_mask","neuropil_mask")])
        masks/=masks.sum(1,keepdims=True)
        layer=ReadoutProjection(masks)
        ids=layer.pixels.cpu().numpy()
        w=masks[:,ids]
        movie=f[f"acquisition/Registered movie {sweep}/data"]
        t,n=spec["test_source"]
        tracks={k:[] for k in ("Raw","Wide","Wide+ROI")}
        changes=[]
        for first in range(t+2,n-2,610):
            stop=min(first+610,n-2)
            block=movie[first-2:stop+2]
            base=predict(block,mean,std,model)
            raw=block[2:-2]
            restored=layer.rebuild(raw,base)
            for k,frames in (("Raw",raw),("Wide",base),("Wide+ROI",restored)):
                tracks[k].append(frames.reshape(len(frames),-1)[:,ids].astype(np.float64) @ w.T)
            changes.append((np.sum((restored-base)**2,dtype=np.float64),base.size))
        tracks={k:np.concatenate(p) for k,p in tracks.items()}
        c,e=spec["calibration"]
        cal=movie[c:e].reshape(e-c,-1)[:,ids].astype(np.float64) @ w.T
    spikes,quiet=windows(ap,time)
    out=[]
    for beta in (0.,.4,.8,1.):
        f0=np.percentile(cal[:,0]-beta*cal[:,1],20)
        for method,comp in tracks.items():
            trace=comp[:,0]-beta*comp[:,1]
            p=responses(trace,time,spikes,f0)
            q=responses(trace,time,quiet,f0)
            auc=(rankdata(np.r_[p,q])[:len(p)].sum()-len(p)*(len(p)+1)/2)/(len(p)*len(q)) if len(p) and len(q) else None
            out.append({"subject":subject,"indicator":asset["indicator"],"method":method,"neuropil_beta":beta,
                        "auroc":auc,"contrast_dff":p.mean()-q.mean() if len(p) and len(q) else None,
                        "max_soma_difference_from_raw":np.max(np.abs(comp[:,0]-tracks["Raw"][:,0])),
                        "max_neuropil_difference_from_raw":np.max(np.abs(comp[:,1]-tracks["Raw"][:,1])),
                        "projection_change_rms_image_au":np.sqrt(sum(v for v,_ in changes)/sum(n for _,n in changes)),
                        "raw_vs_primary_max_au":np.max(np.abs(tracks["Raw"][:,0]-.8*tracks["Raw"][:,1]-native)),
                        "support_pixels":len(ids),"total_pixels":masks.shape[1],"events":len(p),"quiet":len(q)})
    folder=OUTPUT/"readout"/"ephys"/subject
    write_csv(folder/"scores.csv",out)
    np.savez_compressed(folder/"components.npz",time=time,**tracks)
    print("readout",subject,flush=True)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject")
    subject=parser.parse_args().subject
    initialise()
    torch.backends.cuda.matmul.allow_tf32=False
    for a in read_json(OUTPUT/"dandi_assets.json")["assets"]:
        if a["subject"]==subject:
            verify(a)
