"""Score time-matched causal estimators on paired optics and independent clean simulations."""
import argparse

import numpy as np
import torch

from cuda_supplement_common import MovieBatch, SEEDS, hardware, image_metrics, initialise, train_model, write_csv, write_json
from cuda_supplement_paired import event_scores, map_reference, project, reference_events
from prepare_spectral_evidence import DATA, OPTICAL_TEST, OUTPUT
from run_spectral_paired import RECORDS, event_readout, prefix, spatial, split_scores, split_setup, subregions
from run_spectral_windows import architecture
from run_transient_simulation import CONDITIONS, movies
from spectral_innovation import gain_map, reconstruct


OUT = OUTPUT/"causal_reference"
OFFSETS = {"Sym6":(-7,-4,-1,1,4,7),"Past6":(-7,-6,-5,-4,-2,-1)}
EDGE = 7
SIM_TRAIN = tuple(range(1101,1105))
SIM_VAL = (1105,1106)
SIM_TEST = tuple(range(1121,1133))


class EqualCentres(MovieBatch):
    def __init__(self, clips, mean, std, offsets):
        super().__init__(clips,mean,std,offsets)
        starts = np.cumsum([0,*map(len,clips)])
        self.centres = torch.as_tensor(np.concatenate([np.arange(a+EDGE,b-EDGE)
                                       for a,b in zip(starts[:-1],starts[1:])]),device="cuda")


def fit(train,val,out,mean,std):
    models = {}
    for method,offsets in OFFSETS.items():
        tr, va = [EqualCentres(x,mean,std,offsets) for x in (train,val)]
        for seed in SEEDS:
            models[method,seed] = train_model(method,seed,tr,va,15,out/"training"/method/str(seed),
                                             factory=lambda:architecture("TMASR",3))
        del tr, va
    return models


@torch.inference_mode()
def estimates(low,models,mean,std,margin=0):
    crop = slice(margin,-margin or None)
    raw = low[EDGE:-EDGE,crop,crop]
    yield "Raw",-1,raw.astype(np.float32)
    gaussian = gain_map(raw.shape[1:],None,"gaussian")
    yield "SingleGaussian",-1,reconstruct(raw,np.zeros(raw.shape,dtype=np.float32),gaussian)
    for name,offsets in OFFSETS.items():
        batch = EqualCentres([low],mean,std,offsets)
        means = torch.cat([x.mean(1)[:,crop,crop] for x,_ in batch.batches()]).cpu().numpy()*std+mean
        yield name+"Mean",-1,means
        for seed in SEEDS:
            model = models[name,seed]
            base = torch.cat([model(x)[:,0,crop,crop] for x,_ in batch.batches()]).cpu().numpy()*std+mean
            yield name,seed,base
            yield name+"+current",seed,reconstruct(raw,base,gaussian)


def optical(record):
    out = OUT/"optical"/record
    if (out/"cross_split_events.csv").exists():
        return
    low0 = prefix(record,"low")
    mean,std = float(low0[:100].mean()),float(low0[:100].std())
    models = fit([low0[:900]],[low0[900:1200]],out,mean,std)
    info,points,margin = spatial(record)
    cal = map_reference(prefix(record,"high")[900:1200],info)
    start,stop = OPTICAL_TEST[record]
    write_json(out/"protocol.json",{"hardware":hardware(),"train":[0,900],"validation":[900,1200],
               "test":[start,stop],"centres":[start+EDGE,stop-EDGE],
               "offsets":OFFSETS,"seeds":SEEDS,"normalization":[mean,std]})
    low,high = [np.load(DATA/"causal_optical"/f"{record}_{role}.npy",mmap_mode="r") for role in ("low","high")]
    ref = map_reference(high[EDGE:-EDGE],info)
    actual = project(ref,points)
    events = list(reference_events(actual,project(cal,points)))
    truth = event_readout(actual,events)
    split = split_setup(ref,cal,points)
    black,white = info["low_calibration_p01"],info["low_calibration_p99"]
    images,whole,separate = [],[],[]
    for method,seed,x in estimates(low,models,mean,std,margin):
        field = {"recording":record,"method":method,"seed":seed}
        trace = project(x,points)
        images.append({**field,**image_metrics(x-black,ref-black,white-black),"centres":len(x)})
        rows = event_scores(trace,actual,events,field,start+EDGE)
        for row,value,target in zip(rows,event_readout(trace,events),truth):
            row["fixed_relative_error"] = (value-target)/target
        whole.extend(rows)
        separate.extend(split_scores(subregions(x,points),split,{**field,"first_centre":start+EDGE}))
    write_csv(out/"images.csv",images)
    write_csv(out/"whole_events.csv",whole)
    write_csv(out/"cross_split_events.csv",separate)
    print(record,len(ref),"centres",len(events),"whole ROI events",sum(len(x[0]) for x in split),"split events",flush=True)


def clean_events(model_trace,truth,events,field):
    rows = []
    for event in events:
        c,t = event["cell"],event["frame"]-EDGE
        pre,peak = slice(t-8,t-3),slice(t-2,t+3)
        r = truth[:,c]-np.median(truth[pre,c])
        p = model_trace[:,c]-np.median(model_trace[pre,c])
        idx = t-2+int(r[peak].argmax())
        if r[idx]<=1e-4:
            continue
        rows.append({**field,**event,"truth":r[idx],"fixed_relative_error":(p[idx]-r[idx])/r[idx],
                     "window_relative_error":(p[peak].max()-r[idx])/r[idx],
                     "peak_shift_ms":(t-2+int(p[peak].argmax())-idx)*1000/30})
    return rows


def simulation():
    out = OUT/"simulation"
    if (out/"events.csv").exists():
        return
    train,val = [[m["noisy"] for noise in CONDITIONS for _,_,m in movies(s,noise)] for s in (SIM_TRAIN,SIM_VAL)]
    train_tensor = np.concatenate(train)
    mean,std = float(train_tensor.mean()),float(train_tensor.std())
    models = fit(train,val,out,mean,std)
    write_json(out/"protocol.json",{"hardware":hardware(),"train":SIM_TRAIN,"validation":SIM_VAL,"test":SIM_TEST,
               "offsets":OFFSETS,"seeds":SEEDS,"normalization":[mean,std]})
    images,events = [],[]
    for noise in CONDITIONS:
        for signal,peak,m in movies(SIM_TEST,noise):
            fp = m["footprints"].reshape(8,-1).T
            a = np.column_stack((fp,np.ones(len(fp))))
            projection = torch.as_tensor(np.linalg.pinv(a,rcond=1e-6),device="cuda",dtype=torch.float32)
            clean,raw = [m[k][EDGE:-EDGE] for k in ("clean","noisy")]
            truth = m["clean_traces"].T[EDGE:-EDGE]
            for name,seed,x in estimates(m["noisy"],models,mean,std):
                trace = (torch.as_tensor(x,device="cuda").flatten(1)@projection.T).cpu().numpy()[:,:8]
                field = {"noise":noise,"signal":signal,"photons":peak,"method":name,"seed":seed}
                images.append({**field,**image_metrics(x,clean,1.),
                               "observed_mse":float(np.mean((x-raw)**2)),
                               "trace_rmse":float(np.sqrt(np.mean((trace-truth)**2)))})
                events.extend(clean_events(trace,truth,m["events"],field))
        print(noise,"clean reference complete",flush=True)
    write_csv(out/"images.csv",images)
    write_csv(out/"events.csv",events)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("simulation","optical"))
    args = parser.parse_args()
    initialise()
    if args.mode=="simulation":
        simulation()
    else:
        for recording in RECORDS:
            optical(recording)
