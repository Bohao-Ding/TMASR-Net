"""Compare source-frozen four- and sixty-neighbour weights on independently timed spikes."""
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import rankdata

from cuda_supplement_common import hardware, initialise, write_csv, write_json
from prepare_spectral_evidence import DATA, OUTPUT
from run_long_window_controls import prediction
from run_spectral_ephys import fluorescence, response_levels, responses, source_spikes, weights, windows
from run_spectral_paired import read_json
from run_spectral_windows import architecture
from spectral_innovation import fit_spectra, gain_map, reconstruct


def evaluate(asset, cohort, models):
    out = OUTPUT / "ephys_transfer" / asset["subject"]
    if (out / "summary.csv").exists():
        return
    with h5py.File(DATA / "dandi" / Path(asset["path"]).name, "r", rdcc_nbytes=160*1024**2) as file:
        ac = file["acquisition"]
        sweeps = sorted(int(k.rsplit(" ", 1)[-1]) for k in ac if k.startswith("Registered movie "))
        for sweep in sweeps:
            key = f"ophys of movie {sweep}"
            if key in file["processing"]:
                group = file["processing"][key]
                segment = group["ImageSegmentation/MovieSegmentation"]
                marked = np.flatnonzero(segment["recorded_with_ephys"][:])
                if len(marked) == 1:
                    break
        else:
            raise ValueError(f"{asset['path']} lacks a unique ephys-marked soma in a registered sweep")
        index = int(marked[0])
        roi, neuropil = [weights(segment[k][index]) for k in ("image_mask", "neuropil_mask")]
        movie = ac[f"Registered movie {sweep}/data"]
        times = group["Fluorescence/RoiResponseSeries/timestamps"][:]
        size = len(movie)
        frame_period = float(np.median(np.diff(times)))
        first, boundary = int(.3*size), size//2
        early = movie[:100]
        mean, std = float(early.mean()), float(early.std())
        calibration = movie[first:min(first+300,boundary)]
        f0 = float(np.percentile(fluorescence(calibration, roi, neuropil), 20))
        valid_f0 = bool(np.isfinite(f0) and f0 > 0)
        fits, gains = {}, {}
        for w, model in models.items():
            prior = prediction(calibration, mean, std, 0, model, w)
            fits[w] = fit_spectra(calibration[28:-28], prior)
            gains[w] = {k:gain_map(prior.shape[1:], fits[w], k) for k in ("colored", "gaussian")}
        write_json(out/"freeze.json", {"hardware":hardware(), "cohort":cohort, "asset_id":asset["asset_id"],
                   "sweep":sweep, "roi":index, "training_source":"mouse_04 matched windows seed 0",
                   "calibration":[first,first+len(calibration)], "test_source":[boundary,size],
                   "source_training_period_seconds":1/30, "target_median_frame_period_seconds":frame_period,
                   "target_axis_order":"NWB array order, no transpose",
                   "neighbor_offsets_frames":{str(w):list(range(-w,0))+list(range(1,w+1)) for w in models},
                   "normalization":[mean,std], "raw_f0":f0 if np.isfinite(f0) else None,
                   "positive_raw_f0":valid_f0, "spectra":fits})
        traces = {n:[] for n in ("Raw","Mean4","Mean60","T4","T4+colored","T4+gaussian",
                                 "T60","T60+colored","T60+gaussian")}
        for start in range(boundary+30, size-30, 600):
            end = min(start+600, size-30)
            block = movie[start-30:end+30]
            raw = block[30:-30]
            traces["Raw"].append(fluorescence(raw, roi, neuropil))
            for w, model in models.items():
                label = f"T{2*w}"
                avg = prediction(block, mean, std, 0, None, w)
                traces[f"Mean{2*w}"].append(fluorescence(avg, roi, neuropil))
                base = prediction(block, mean, std, 0, model, w)
                traces[label].append(fluorescence(base, roi, neuropil))
                for k, g in gains[w].items():
                    adjusted = reconstruct(raw, base, g)
                    traces[label+"+"+k].append(fluorescence(adjusted, roi, neuropil))
        times = times[boundary+30:size-30]
        ap = source_spikes(file, sweep)
        archive = (group["Fluorescence/RoiResponseSeries/data"][index, boundary+30:size-30] -
                   .8*group["Fluorescence/NeuropilResponseSeries/data"][index, boundary+30:size-30])
    traces = {k:np.concatenate(v) for k,v in traces.items()}
    spikes, quiet = windows(ap, times)
    spikes = spikes[np.isfinite(responses(traces["Raw"], times, spikes, 1.))]
    quiet = quiet[np.isfinite(responses(traces["Raw"], times, quiet, 1.))]
    native = responses(traces["Raw"], times, spikes, 1.)
    rows, samples = [], []
    for method, trace in traces.items():
        spike_levels, quiet_levels = [response_levels(trace, times, stamps) for stamps in (spikes, quiet)]
        a, q = [levels[:,1]-levels[:,0] for levels in (spike_levels, quiet_levels)]
        n, m = len(a), len(q)
        common = {"subject":asset["subject"],"indicator":asset["indicator"],"cohort":cohort,"method":method}
        rows.append({**common,"events":n,"quiet":m,"fps":1/np.median(np.diff(times)),
                     "raw_archive_corr":np.corrcoef(traces["Raw"],archive)[0,1],
                     "auroc":(rankdata(np.r_[a,q])[:n].sum()-n*(n+1)/2)/(n*m) if n and m else None,
                     "contrast_dff":float((a.mean()-q.mean())/f0) if n and m and valid_f0 else None,
                     "quiet_sd":float(q.std()/f0) if m and valid_f0 else None,
                     "event_mae_raw":float(np.abs(a-native).mean()/f0) if n and valid_f0 else None})
        for group, stamps, values, levels in (("AP",spikes,a,spike_levels),("quiet",quiet,q,quiet_levels)):
            samples.extend({**common,"window":group,"time":t,"response_dff":v/f0 if valid_f0 else None,
                            "response_source_units":v,"baseline_source_units":pre,"post_source_units":post}
                           for t,v,(pre,post) in zip(stamps,values,levels))
    np.savez_compressed(out/"traces.npz", time=times, spike_times=ap, **traces)
    write_csv(out/"events.csv", samples, fieldnames=["subject","indicator","cohort","method","window","time",
                                                  "response_dff","response_source_units",
                                                  "baseline_source_units","post_source_units"])
    write_csv(out/"summary.csv", rows)
    print(cohort,asset["subject"],len(spikes),"spikes",len(quiet),"quiet",flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", nargs="?", choices=("earlier_nine","new_six"))
    requested = parser.parse_args().cohort
    initialise()
    models = {}
    for width in (2,30):
        model = architecture("TMASR",width)
        path = OUTPUT / "windows/mouse_04/training" / f"w{width}/TMASR/0/best.pt"
        model.load_state_dict(torch.load(path,weights_only=True)["model"])
        models[width] = model.eval()
    for cohort, manifest in (("earlier_nine","dandi_assets.json"),("new_six","dandi_transfer_assets.json")):
        if requested and requested != cohort:
            continue
        for entry in read_json(OUTPUT/manifest)["assets"]:
            evaluate(entry, cohort, models)
