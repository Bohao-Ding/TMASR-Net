"""Time-matched causal fluorescence comparison with a sealed animal cohort."""
import argparse
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import rankdata

from cuda_supplement_common import BATCH, hardware, initialise, train_model, write_csv, write_json
from prepare_spectral_evidence import DATA, OUTPUT
from run_spectral_ephys import fluorescence, response_levels, source_spikes, weights
from run_spectral_paired import read_json
from run_spectral_windows import architecture
from spectral_innovation import apply_gain, gain_map


OUT = OUTPUT / "causal_time"
HALF = .250
SIX = (9, 30, 55, 90, 145, 240)
LAGS = {"Sym12": [-x for x in SIX[::-1]] + list(SIX),
        "Past12": [-x for x in (240, 210, 178, 145, 116, 90, 72, 55, 42, 30, 19, 9)],
        "Past6": [-x for x in SIX[::-1]]}


def eligible(clock):
    return np.flatnonzero((clock >= clock[0] + HALF) & (clock <= clock[-1] - HALF))


def sample_indices(clock, centres, lag_ms):
    requested = clock[centres, None] + .001 * np.asarray(lag_ms)
    right = np.clip(np.searchsorted(clock, requested), 1, len(clock) - 1)
    left = right - 1
    ind = np.where(requested - clock[left] <= clock[right] - requested, left, right)
    lag = clock[ind] - clock[centres, None]
    if not (np.all(lag * np.asarray(lag_ms) > 0) and np.all(np.abs(lag) <= HALF)
            and np.all(np.diff(ind, axis=1) > 0)):
        raise ValueError("Timestamp schedule requires distinct frames on the specified side within 250 ms")
    return ind


class ClockBatch:
    def __init__(self, clip, clock, lags, mean, std, centres=None):
        self.frames = torch.as_tensor(np.asarray(clip).astype(np.float32), device="cuda")
        self.frames.sub_(mean).div_(std)
        centres = eligible(clock) if centres is None else centres
        self.centres = torch.as_tensor(centres, device="cuda")
        self.indices = torch.as_tensor(sample_indices(clock, centres, lags), device="cuda")

    def batches(self, shuffle=False):
        rows = torch.arange(len(self.centres), device="cuda")
        if shuffle:
            rows = rows[torch.randperm(len(rows), device="cuda")]
        for row in rows.split(BATCH):
            inputs = self.frames[self.indices[row]].contiguous(memory_format=torch.channels_last)
            yield inputs, self.frames[self.centres[row], None]


def registered_sweeps(file):
    for sweep in sorted(int(k.rsplit(" ",1)[-1]) for k in file["acquisition"] if k.startswith("Registered movie ")):
        key = f"ophys of movie {sweep}/ImageSegmentation/MovieSegmentation/recorded_with_ephys"
        if key in file["processing"] and np.count_nonzero(file["processing"][key][:]) == 1:
            yield sweep


@contextmanager
def recording(asset, requested_sweep=None):
    path = DATA / "dandi" / Path(asset["path"]).name
    if path.stat().st_size != asset["bytes"]:
        raise ValueError(f"Incomplete archived asset {path.name}")
    with h5py.File(path, "r", rdcc_nbytes=160*1024**2) as file:
        ac = file["acquisition"]
        names = list(registered_sweeps(file))
        sweep = names[0] if requested_sweep is None else requested_sweep
        group = file["processing"][f"ophys of movie {sweep}"]
        segment = group["ImageSegmentation/MovieSegmentation"]
        marked = np.flatnonzero(segment["recorded_with_ephys"][:])
        roi, neuropil = [weights(segment[k][int(marked[0])]) for k in ("image_mask", "neuropil_mask")]
        movie = ac[f"Registered movie {sweep}/data"]
        clock = group["Fluorescence/RoiResponseSeries/timestamps"][:]
        if len(clock) != len(movie) or not np.all(np.diff(clock) > 0):
            raise ValueError(f"Unexpected timestamp clock in {path.name}")
        yield movie, clock, roi, neuropil, file, sweep


def event_times(spike_times, clock):
    left, right = clock[0] + .45, clock[-1] - .40
    ap = spike_times[(spike_times >= left) & (spike_times <= right)]
    quiet = np.arange(left, right, .85)
    def counts(t):
        return np.searchsorted(spike_times, t+.40, side="right") - np.searchsorted(spike_times, t-.45)
    return ap[counts(ap) == 1], quiet[counts(quiet) == 0]


def quiet_diff(trace, clock, quiet):
    chunks = [trace[a:b] for a,b in np.searchsorted(clock, quiet[:,None]+[-.20,.15])]
    diffs = [np.diff(x) for x in chunks if len(x)>1]
    return float(np.std(np.concatenate(diffs))/np.sqrt(2)) if diffs else None


def summarise(traces, clock, spike_times, f0, common):
    ap, quiet = event_times(spike_times, clock)
    amp_ok = np.isfinite(f0) and f0 > 0
    rows, events = [], []
    for name, trace in traces.items():
        spike, rest = [response_levels(trace, clock, stamps) for stamps in (ap, quiet)]
        a, q = np.diff(spike, axis=1)[:,0], np.diff(rest, axis=1)[:,0]
        n, m = len(a), len(q)
        pre, post = (spike.mean(0)-rest.mean(0))/f0 if n and m and amp_ok else (None, None)
        auroc = float((rankdata(np.r_[a,q])[:n].sum()-n*(n+1)/2)/(n*m)) if n and m else None
        row = {**common,"method":name,"spikes":n,"quiet":m,"baseline_dff":pre,"post_dff":post,
               "contrast_dff":post-pre if pre is not None else None,"auroc":auroc,
               "quiet_response_sd_dff":float(q.std()/f0) if m>=2 and amp_ok else None,
               "quiet_frame_noise_dff":quiet_diff(trace/f0,clock,quiet) if m and amp_ok else None}
        rows.append(row)
        for group, stamps, levels in (("AP",ap,spike),("quiet",quiet,rest)):
            events.extend({**common,"method":name,"group":group,"time":t,"baseline_source":lo,"post_source":hi}
                          for t,(lo,hi) in zip(stamps,levels))
    return rows, events, ap, quiet


@torch.inference_mode()
def predict_trace(movie, clock, centres, models, mean, std, project, gain):
    trace = {k:[] for k in ("Raw","SingleGaussian","SymMean","PastMean",*models,"Sym12+current","Past12+current")}
    for targets in np.array_split(centres, max(1, int(np.ceil(len(centres)/520)))):
        selected = {k:sample_indices(clock, targets, LAGS[k]) for k in models}
        lo = min(min(x[0]) for x in selected.values())
        hi = max(max(x[-1]) for x in selected.values())+1
        frames = torch.as_tensor(movie[lo:hi].astype(np.float32), device="cuda")
        frames.sub_(mean).div_(std)
        raw = frames[targets-lo]
        trace["Raw"].append(project(raw*std+mean))
        trace["SingleGaussian"].append(project(apply_gain(raw,torch.zeros_like(raw),gain)*std+mean))
        for name, model in models.items():
            ind = torch.as_tensor(selected[name]-lo, device="cuda")
            predictions, means = [], []
            for idx in ind.split(16):
                windows = frames[idx].contiguous(memory_format=torch.channels_last)
                predictions.append(model(windows)[:,0])
                if name != "Past6":
                    means.append(windows.mean(1))
            prediction = torch.cat(predictions)
            trace[name].append(project(prediction*std+mean))
            if name != "Past6":
                trace["SymMean" if name=="Sym12" else "PastMean"].append(project(torch.cat(means)*std+mean))
                trace[name+"+current"].append(project(apply_gain(raw,prediction,gain)*std+mean))
    return {k:np.concatenate(v) for k,v in trace.items()}


def evaluate(asset, cohort, methods, *, requested_sweep=None, primary=None):
    out = OUT / cohort / asset["subject"]
    if (out/"summary.csv").exists():
        return
    with recording(asset,requested_sweep) as (movie,clock,roi,neuropil,nwb,sweep):
        size = len(movie)
        v, c, test = int(.2*size), int(.3*size), size//2
        train_end, val_end, cal_end = min(900,v), min(v+300,c), min(c+300,test)
        cal = movie[c:cal_end]
        if primary is None:
            training,val = movie[:train_end],movie[v:val_end]
            mean,std = float(training[:100].mean()),float(training[:100].std())
        else:
            mean,std = read_json(primary/"protocol.json")["normalization"]
        f0 = float(np.percentile(fluorescence(cal,roi,neuropil),20))
        models = {}
        for name in methods:
            lags = LAGS[name]
            if primary is None:
                tr = ClockBatch(training,clock[:train_end],lags,mean,std)
                va = ClockBatch(val,clock[v:val_end],lags,mean,std)
                models[name] = train_model(name,0,tr,va,15,out/"training"/name,
                                           factory=lambda:architecture("TMASR",len(lags)//2))
                del tr, va
            else:
                model = architecture("TMASR",len(lags)//2)
                model.load_state_dict(torch.load(primary/"training"/name/"best.pt",weights_only=True)["model"])
                models[name] = model.eval()
        if primary is None:
            del training, val
        del cal
        centres = test + eligible(clock[test:])
        delay = {}
        for name in models:
            actual = clock[sample_indices(clock,centres,LAGS[name])] - clock[centres,None]
            delay[name] = {"lag_ms_min":float(actual.min()*1000),"lag_ms_max":float(actual.max()*1000),
                           "offset_ms_medians":(np.median(actual,axis=0)*1000).tolist(),
                           "acquisition_wait_ms_median":float(max(0,np.median(actual.max(1))*1000))}
        write_json(out/"protocol.json",{"hardware":hardware(),"asset_id":asset["asset_id"],"sweep":sweep,
                   "train":[0,train_end] if primary is None else None,
                   "validation":[v,val_end] if primary is None else None,
                   "primary_weights":str(primary.relative_to(OUT)) if primary is not None else None,
                   "calibration":[c,cal_end],"test":[test,size],
                   "test_centres":[int(centres[0]),int(centres[-1])+1],"normalization":[mean,std],
                   "raw_f0":f0 if np.isfinite(f0) else None,"timestamp_receipt":delay})
        gain = gain_map(movie.shape[1:],None,"gaussian")
        def project(tensor):
            return fluorescence(tensor.cpu().numpy(),roi,neuropil)
        traces = predict_trace(movie,clock,centres,models,mean,std,project,gain)
        time = clock[centres]
        spike_times = source_spikes(nwb,sweep)
        common = {"cohort":cohort,"subject":asset["subject"],"indicator":asset["indicator"]}
        rows,events,ap,quiet = summarise(traces,time,spike_times,f0,common)
        from causal_ephys_diagnostics import interventions
        interventions(out,movie,clock,ap,quiet,models,mean,std,project,f0)
        np.savez_compressed(out/"traces.npz",time=time,spike_times=spike_times,**traces)
        write_csv(out/"events.csv",events,fieldnames=[*common,"method","group","time","baseline_source","post_source"])
        write_csv(out/"summary.csv",rows)
        print(cohort,asset["subject"],len(ap),"AP",len(quiet),"quiet",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort",choices=("development","confirmation","confirmation_extra","audit"))
    parser.add_argument("--available-only", action="store_true")
    args = parser.parse_args()
    initialise()
    if args.cohort == "development":
        methods, manifest = LAGS, "dandi_assets.json"
    else:
        freeze = read_json(OUT/"confirmation_freeze.json")
        methods, manifest = freeze["trained_methods"], "dandi_transfer_assets.json"
        if args.cohort=="audit":
            manifest = "dandi_audit_assets.json"
            freeze = read_json(OUT/"audit_freeze.json")
        if freeze["assets"] != [a["asset_id"] for a in read_json(OUTPUT/manifest)["assets"]]:
            raise ValueError("Confirmation assets do not match the development freeze")
    for animal in read_json(OUTPUT/manifest)["assets"]:
        if args.available_only and not (DATA/"dandi"/Path(animal["path"]).name).is_file():
            continue
        if args.cohort=="confirmation_extra":
            prior = OUT/"confirmation"/animal["subject"]
            primary_sweep = read_json(prior/"protocol.json")["sweep"]
            with h5py.File(DATA/"dandi"/Path(animal["path"]).name,"r") as nwb:
                sweeps = list(registered_sweeps(nwb))
            for sweep in sweeps:
                if sweep!=primary_sweep:
                    evaluate(animal,args.cohort,methods,requested_sweep=sweep,primary=prior)
        else:
            evaluate(animal,args.cohort,methods)
