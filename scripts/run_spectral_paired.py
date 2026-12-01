"""Freeze frequency corrections on old prefixes and score fresh optical intervals."""
import argparse
import json

import numpy as np
import torch

from cuda_supplement_common import OUTPUT as PRIOR, SEEDS, hardware, image_metrics, initialise, model_for, predict, write_csv, write_json
from cuda_supplement_paired import RECORDINGS, event_scores, load_pair, map_reference, project, reference_events
from prepare_spectral_evidence import DATA, OUTPUT, START, STOP
from prepare_transient_holdout import HOLDOUT
from run_transient_improvement import OUTPUT as PREVIOUS
from spectral_innovation import fit_spectra, gain_map, reconstruct
from transient_models import correct

RECORDS = (*RECORDINGS, "fly_01")
VARIANTS = {"Wide": ("white", "colored", "gaussian", "protected", "optical"),
            "FullRes": ("colored", "protected"), "Mean4": ("colored", "protected")}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prefix(record, role):
    if record == "fly_01":
        return np.load(HOLDOUT / f"{record}_{role}.npy", mmap_mode="r")
    return load_pair(record, role)


def bases():
    return [("Mean4", -1), *((name, seed) for name in ("Wide", "FullRes") for seed in SEEDS)]


def network(record, name, seed):
    if name == "Mean4":
        return None
    architecture = "TMASR" if name == "Wide" else name
    if record == "fly_01":
        path = PREVIOUS / "paired" / record / "training" / name
    else:
        path = PRIOR / "paired" / record / architecture
    model = model_for(architecture)
    model.load_state_dict(torch.load(path / str(seed) / "best.pt", weights_only=True)["model"])
    return model.eval()


def spatial(record):
    info = read_json(PREVIOUS / "paired" / record / "calibration.json")
    return info, np.array(info["roi_centres_yx"]), info["score_margin"]


def fit(record):
    info, _, m = spatial(record)
    low = prefix(record, "low")
    mean, std = float(low[:100].mean()), float(low[:100].std())
    calibration = low[1200:1500]
    reference = map_reference(prefix(record, "high")[1202:1498], info)
    fits = {}
    for name, seed in bases():
        base = predict(calibration, mean, std, network(record, name, seed))
        fits[f"{name}:{seed}"] = fit_spectra(calibration[:,m:-m,m:-m], base[:,m:-m,m:-m], reference)
    write_json(OUTPUT / "paired" / record / "freeze.json", {"hardware": hardware(), "fit_frames": [1200,1500],
               "source_test": [START,STOP], "normalization": [mean,std], "fits":fits})
    print("frozen",record,flush=True)


def subregions(movie, points):
    y, x = np.mgrid[-4:5,-4:5]
    traces = []
    for keep in (y<=-2, y>=2):
        select = keep & (x*x+y*y<=16)
        yy, xx = points[:,0,None]+y[select], points[:,1,None]+x[select]
        traces.append(movie[:,yy,xx].mean(-1, dtype=np.float64))
    return traces


def event_readout(traces, events):
    amplitude = []
    for roi, t, _ in events:
        base = np.median(traces[t-28:t-8,roi])
        amplitude.append((traces[t,roi]-base))
    return np.asarray(amplitude)


def split_setup(ref, cal, pts):
    halves = subregions(ref,pts)
    calibrations = subregions(cal,pts)
    sets = []
    for side,(a,ac) in enumerate(zip(halves,calibrations)):
        events = list(reference_events(a,ac))
        a0 = np.array([f0 for _,_,f0 in events])
        b = halves[1-side]
        b0 = np.array([np.median(b[t-28:t-8,roi]) for roi,t,_ in events])
        sets.append((events, event_readout(a,events)/a0, event_readout(b,events)/b0, b0))
    return sets


def split_scores(halves, sets, field):
    result = []
    for side,(events,a,b,b0) in enumerate(sets):
        p = event_readout(halves[1-side], events)/b0
        for (roi,t,_), aa, bb, pp in zip(events,a,b,p):
            result.append({**field, "select_half":side, "roi":roi,"frame":field["first_centre"]+t,
                           "selected_ref_dff":aa,"opposite_ref_dff":bb,"opposite_estimate_dff":pp})
    return result


def evaluate(record, audit=False):
    info, points, m = spatial(record)
    frozen = read_json(OUTPUT / "paired" / record / "freeze.json")
    mean, std = frozen["normalization"]
    older = read_json(PREVIOUS / "paired" / record / "freeze.json")["spatial_weights"]
    if audit and record=="fly_01":
        start = 1500
        low, high = [prefix(record, role)[start:2300] for role in ("low","high")]
    else:
        start, folder = (3300,HOLDOUT) if audit else (START,DATA/"paired")
        low, high = [np.load(folder / f"{record}_{role}.npy",mmap_mode="r") for role in ("low","high")]
    reference = map_reference(high[2:-2], info)
    cal = map_reference(prefix(record,"high")[900:1200], info)
    ref = project(reference, points)
    events = list(reference_events(ref, project(cal, points)))
    split = split_setup(reference, cal, points)
    raw = low[2:-2,m:-m,m:-m]
    images, outcomes, split_rows = [], [], []
    signals = {"reference":ref}
    def score(method, seed, pred):
        field = {"recording":record,"method":method,"training_seed":seed,"first_centre":start+2}
        trace = project(pred,points)
        half = subregions(pred,points)
        split_rows.extend(split_scores(half,split,field))
        rows = event_scores(trace,ref,events,field,start+2)
        fixed, truth = event_readout(trace,events), event_readout(ref,events)
        for row,x,y in zip(rows,fixed,truth):
            row["fixed_relative_error"] = (x-y)/y
        outcomes.extend(rows)
        signals[f"{method}_{seed}"] = trace
        if audit:
            return
        black = info["low_calibration_p01"]
        scale = info["low_calibration_p99"]-black
        pieces = []
        for k in range(0,len(pred),64):
            sel = slice(k,k+64)
            metrics = image_metrics(pred[sel].astype(np.float32)-black,reference[sel]-black,scale)
            pieces.append((len(pred[sel]), list(metrics.values())))
        w, metrics = zip(*pieces)
        psnr, _, ssim = np.average(metrics,weights=w,axis=0)
        rmse = np.sqrt(np.average(np.square(np.array(metrics)[:,1]),weights=w))
        centred = (trace-trace.mean(0))-(ref-ref.mean(0))
        corr = [np.corrcoef(x,y)[0,1] for x,y in zip(trace.T,ref.T)]
        images.append({**field,"frames":len(ref),"psnr_db":psnr,"rmse":rmse,"ssim":ssim,
                       "roi_mean_corr":np.mean(corr),"roi_centred_rmse":np.sqrt(np.mean(centred**2))})
    score("Raw",-1,raw)
    for name, seed in ([("Wide",0)] if audit else bases()):
        full = predict(low,mean,std,network(record,name,seed))
        base = full[:,m:-m,m:-m]
        score(name,seed,base)
        if name == "Wide":
            score(name+"+old5x5",seed,correct(low[2:-2],full,older[f"Wide:{seed}"])[:,m:-m,m:-m])
        if not audit:
            for kind in VARIANTS[name]:
                gain = gain_map(base.shape[1:],frozen["fits"][f"{name}:{seed}"],kind)
                score(name+"+"+kind,seed,reconstruct(raw,base,gain))
    out = OUTPUT / "paired" / record / ("development_audit" if audit else "test")
    if images:
        write_csv(out/"images.csv",images)
    write_csv(out/"events.csv",outcomes)
    write_csv(out/"split_events.csv",split_rows)
    np.savez_compressed(out/"traces.npz",**signals)
    write_json(out/"counts.json",{"first":start,"last_exclusive":start+len(low),"centres":len(ref),"events":len(events),
                                  "split_events":[len(v[0]) for v in split]})
    print(record,"audit" if audit else "test",len(events),"whole ROI events",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","audit","test"))
    parser.add_argument("records",nargs="*")
    args=parser.parse_args()
    initialise()
    for recording in args.records or RECORDS:
        if args.stage=="fit":
            fit(recording)
        else:
            evaluate(recording,args.stage=="audit")
