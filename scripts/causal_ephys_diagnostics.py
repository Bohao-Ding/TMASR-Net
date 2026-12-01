"""Swap the post-anchor inputs of a spike and nearby quiet observation."""
import numpy as np
import torch

from cuda_supplement_common import write_csv


@torch.inference_mode()
def interventions(out,movie,clock,ap,quiet,models,mean,std,project,f0,*,legacy=False):
    from run_causal_ephys import LAGS, eligible, sample_indices

    rows = []
    for spike in ap:
        candidates = quiet[np.abs(quiet-spike)>.85]
        donors = candidates[np.argsort(np.abs(candidates-spike),kind="stable")[:2]]
        for donor in donors:
            fields = {"spike":spike,"quiet":donor}
            source = []
            for stamp in (spike,donor):
                start,end = np.searchsorted(clock,[stamp-.47,stamp+.25])
                frames = torch.as_tensor(movie[start:end].astype(np.float32),device="cuda")
                frames.sub_(mean).div_(std)
                t = clock[start:end] - stamp
                targets = eligible(t)
                targets = targets[(t[targets]>=-.20)&(t[targets]<-.04)]
                source.append((frames,t,targets))
            (event,te,ce),(rest,tq,cq) = source
            for method,model in models.items():
                predictions = []
                max_delta = 0.
                for (frames,t,centres),(other,other_t,_) in ((source[0],source[1]),(source[1],source[0])):
                    if legacy:
                        ix = centres[:,None]+np.r_[np.arange(-30,0),np.arange(1,31)]
                    else:
                        ix = sample_indices(t,centres,LAGS[method])
                    original = frames[ix]
                    alternate = original.clone()
                    change = t[ix]>=0
                    requested = t[ix][change]
                    after = np.flatnonzero(other_t>=0)
                    donor_rows = after[np.abs(requested[:,None]-other_t[after]).argmin(1)]
                    alternate[torch.as_tensor(change,device="cuda")] = other[donor_rows]
                    a = model(original.contiguous(memory_format=torch.channels_last))[:,0]
                    b = model(alternate.contiguous(memory_format=torch.channels_last))[:,0]
                    max_delta = max(max_delta,float((a-b).abs().max()))
                    predictions.extend([project(a*std+mean).mean(),project(b*std+mean).mean()])
                ee,eq,qq,qe = predictions
                future = (ee-eq+qe-qq)/2
                past = (ee-qe+eq-qq)/2
                pre_raw = project(event[ce]*std+mean).mean()-project(rest[cq]*std+mean).mean()
                scale = f0 if np.isfinite(f0) and f0>0 else np.nan
                rows.append({**fields,"method":method,"full_ap_minus_quiet":(ee-qq)/scale,
                             "raw_ap_minus_quiet":pre_raw/scale,"future_contribution":future/scale,
                             "past_contribution":past/scale,"max_pixel_change_normalized":max_delta})
    if rows:
        write_csv(out/("legacy_future_swap.csv" if legacy else "future_swap.csv"),rows)


def legacy_development():
    from pathlib import Path

    from cuda_supplement_common import initialise
    from prepare_spectral_evidence import OUTPUT
    from run_causal_ephys import OUT, event_times, recording
    from run_spectral_ephys import fluorescence, source_spikes
    from run_spectral_paired import read_json
    from run_spectral_windows import architecture

    initialise()
    model = architecture("TMASR",30)
    path = OUTPUT/"windows/mouse_04/training/w30/TMASR/0/best.pt"
    model.load_state_dict(torch.load(path,weights_only=True)["model"])
    models = {"LegacySym60":model.eval()}
    for asset in read_json(OUTPUT/"dandi_assets.json")["assets"]:
        out = OUT/"development"/asset["subject"]
        if (out/"legacy_future_swap.csv").exists():
            continue
        protocol = read_json(out/"protocol.json")
        start,stop = protocol["test_centres"]
        with recording(asset) as (movie,clock,roi,neuropil,nwb,sweep):
            ap,quiet = event_times(source_spikes(nwb,sweep),clock[start:stop])
            def project(tensor):
                return fluorescence(tensor.cpu().numpy(),roi,neuropil)
            interventions(out,movie,clock,ap,quiet,models,*protocol["normalization"],project,
                          protocol["raw_f0"],legacy=True)
        print(Path(out).name,"legacy future swap complete",flush=True)


if __name__ == "__main__":
    legacy_development()
