"""Time the camera-frame-to-host processing stage after the last required input arrives."""
import argparse
import time

import numpy as np
import torch

from cuda_supplement_common import hardware, initialise, write_csv, write_json
from prepare_spectral_evidence import OUTPUT
from run_causal_ephys import LAGS, OUT, eligible, recording, sample_indices
from run_spectral_paired import read_json
from run_spectral_windows import architecture
from spectral_innovation import apply_gain, gain_map


@torch.inference_mode()
def measure(movie, clock, models, mean, std, gain):
    centres = eligible(clock)[:128]
    source = torch.as_tensor(movie, dtype=torch.float32).pin_memory()
    capacity = 1+int(round(.53/np.median(np.diff(clock))))
    ring = torch.empty((capacity,*movie.shape[1:]),device="cuda")
    order = ["Raw","SingleGaussian","SymMean","PastMean",*models,"Sym12+current","Past12+current"]
    rows = []
    for turn in range(5):
        for name in (order if turn%2==0 else order[::-1]):
            base = name.split("+",1)[0]
            model_name = {"SymMean":"Sym12","PastMean":"Past12","SingleGaussian":"Raw"}.get(base,base)
            use_current = (name=="Raw" or "+" in name)
            ind = sample_indices(clock,centres,LAGS[model_name]) if model_name!="Raw" else centres[:,None]
            indices = torch.as_tensor(ind%capacity,device="cuda")
            ready = np.maximum(ind.max(1),centres)
            capture_wait = (clock[ready]-clock[centres])*1000
            elapsed, processing = [], []
            loaded = -1
            for row,(centre,arrival) in enumerate(zip(centres,ready)):
                start = time.perf_counter()
                for k in range(loaded+1,arrival+1):
                    ring[k%capacity].copy_(source[k],non_blocking=True)
                    ring[k%capacity].sub_(mean).div_(std)
                loaded = arrival
                before_inference = time.perf_counter()
                if model_name=="Raw":
                    restored = ring[centre%capacity][None]
                    if name=="SingleGaussian":
                        restored = apply_gain(restored,torch.zeros_like(restored),gain)
                else:
                    x = ring.index_select(0,indices[row])[None].contiguous(memory_format=torch.channels_last)
                    restored = x.mean(1) if name.endswith("Mean") else models[model_name](x)[:,0]
                    if use_current:
                        restored = apply_gain(ring[centre%capacity][None],restored,gain)
                (restored*std+mean).cpu()
                end = time.perf_counter()
                processing.append((end-before_inference)*1000)
                elapsed.append((end-start)*1000)
            valid = slice(12,None)
            rows.append({"method":name,"round":turn+1,
                         "acquisition_p50_ms":np.median(capture_wait[valid]),
                         "acquisition_p95_ms":np.quantile(capture_wait[valid],.95),
                         "host_to_host_p50_ms":np.median(elapsed[valid]),
                         "host_to_host_p95_ms":np.quantile(elapsed[valid],.95),
                         "prediction_return_p50_ms":np.median(processing[valid])})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort",choices=("development","confirmation","audit"))
    args = parser.parse_args()
    initialise()
    manifest = {"development":"dandi_assets.json","confirmation":"dandi_transfer_assets.json",
                "audit":"dandi_audit_assets.json"}[args.cohort]
    assets = read_json(OUTPUT/manifest)["assets"]
    for asset in assets:
        out = OUT/args.cohort/asset["subject"]
        if (out/"latency.csv").exists():
            continue
        params = read_json(out/"protocol.json")
        models = {}
        for name in params["timestamp_receipt"]:
            checkpoint = torch.load(out/"training"/name/"best.pt",weights_only=True)
            model = architecture("TMASR",len(LAGS[name])//2)
            model.load_state_dict(checkpoint["model"])
            models[name] = model.eval()
        with recording(asset) as (movie,clock,_,_,_,_):
            start = params["validation"][0]
            stop = start+200
            gain = gain_map(movie.shape[1:],None,"gaussian")
            rows = measure(movie[start:stop],clock[start:stop],models,*params["normalization"],gain)
        write_csv(out/"latency.csv",rows)
        print(asset["subject"],"timing complete",flush=True)
    write_json(OUT/args.cohort/"latency_protocol.json",{"hardware":hardware(),"rounds":5,"warmup_per_round":12,
               "target_frames_per_round":128,"source":"decoded pinned host frames from early validation interval",
               "batch_size":1,"measurement":"transfer + normalize + GPU ring + FP32 forward + host image return"})


if __name__ == "__main__":
    main()
