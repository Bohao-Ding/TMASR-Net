"""Aggregate frozen time-matched comparisons at the animal level."""
import argparse

import numpy as np
import pandas as pd

from run_causal_ephys import OUT


def collect(folder, name):
    parts = [pd.read_csv(p).assign(subject=p.parent.name) for p in sorted(folder.glob(f"*/{name}.csv"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def interval(values):
    rng = np.random.default_rng(1902)
    d = values.dropna()
    groups = [g.to_numpy() for _,g in d.groupby(level="indicator")]
    if not groups:
        return {}
    draws = np.concatenate([rng.choice(g,size=(20000,len(g)),replace=True) for g in groups],axis=1).mean(1)
    return {"n":len(d),"mean":d.mean(),"lo":np.quantile(draws,.025),"hi":np.quantile(draws,.975),
            "above_zero":int((d>0).sum())}


def response_timing(folder):
    from run_spectral_paired import read_json

    rows = []
    grid = np.arange(-20,31)/100
    for path in sorted(folder.glob("*/traces.npz")):
        f0 = read_json(path.with_name("protocol.json"))["raw_f0"]
        if f0 is None or f0<=0:
            continue
        events = pd.read_csv(path.with_name("events.csv")).query("method == 'Raw'")
        with np.load(path) as data:
            clock, spikes = data["time"], data["spike_times"]
            anchors = {}
            for kind,num in (("AP",1),("quiet",0)):
                t = events.loc[events.group==kind,"time"].to_numpy()
                count = np.searchsorted(spikes,t+.55,side="right")-np.searchsorted(spikes,t-.45)
                anchors[kind] = t[(count==num)&(t+.30<=clock[-1])]
            if not all(len(t) for t in anchors.values()):
                continue
            for name in data.files[2:]:
                wave = []
                for t in anchors.values():
                    y = np.interp(t[:,None]+grid,clock,data[name])
                    wave.append(y.mean(0)/f0)
                profile = wave[0]-wave[1]
                profile -= profile[(grid>=-.20)&(grid<-.04)].mean()
                post = grid>=.025
                peak = profile[post].argmax()
                rows.append({"subject":path.parent.name,"method":name,"spikes":len(anchors["AP"]),
                             "quiet":len(anchors["quiet"]),"peak_dff":profile[post][peak],
                             "peak_time_ms":grid[post][peak]*1000,"late_dff":profile[grid>=.15].mean()})
    if rows:
        pd.DataFrame(rows).to_csv(folder/"waveform_timing.csv",index=False)


def summarise(cohort):
    folder = OUT/cohort
    a = collect(folder,"summary")
    a.loc[a.quiet<2,"quiet_response_sd_dff"] = np.nan
    a.to_csv(folder/"animals.csv",index=False)
    endpoints = ["baseline_dff","post_dff","contrast_dff","auroc","quiet_response_sd_dff","quiet_frame_noise_dff"]
    g = a.groupby("method")
    summary = g[endpoints].mean()
    summary["animals"] = g.subject.nunique()
    summary["animals_with_both_windows"] = g.auroc.count()
    summary["animals_with_quiet_response_sd"] = g.quiet_response_sd_dff.count()
    summary[["spikes","quiet"]] = g[["spikes","quiet"]].sum()
    amplitude = ["baseline_dff","post_dff","contrast_dff"]
    raw = a[a.method=="Raw"].set_index("subject")[amplitude].reindex(a.subject)
    native_error = (a[amplitude]-raw.to_numpy()).abs()
    summary = summary.join(native_error.assign(method=a.method.to_numpy()).groupby("method").mean().add_prefix("animal_mae_vs_raw_"))
    summary.to_csv(folder/"means.csv")
    pairs = []
    for endpoint in endpoints:
        p = a.pivot(index=["subject","indicator"],columns="method",values=endpoint)
        for comparison,reference in (("Sym12","Raw"),("Past12","Raw"),("Past12","Sym12"),
                                     ("Past6","Sym12"),("Past6","Past12"),("Past12+current","Past12"),
                                     ("Past12+current","Raw"),("Sym12+current","Sym12"),
                                     ("Past12+current","Sym12+current"),("PastMean","Raw")):
            if comparison in p and reference in p:
                pairs.append({"endpoint":endpoint,"method":comparison,"control":reference,
                              **interval(p[comparison]-p[reference])})
    pd.DataFrame(pairs).to_csv(folder/"paired.csv",index=False)
    swaps = pd.concat([collect(folder,"future_swap"),collect(folder,"legacy_future_swap")],ignore_index=True)
    if not swaps.empty:
        swap_columns = ["full_ap_minus_quiet","raw_ap_minus_quiet","future_contribution","past_contribution"]
        swaps = swaps.merge(a[["subject","indicator"]].drop_duplicates(),on="subject")
        keys = ["subject","indicator","method"]
        animals = swaps.groupby([*keys,"spike"])[swap_columns].mean().groupby(keys).mean()
        animals["max_pixel_change_normalized"] = swaps.groupby(keys).max_pixel_change_normalized.max()
        animals["excess_above_raw"] = animals.full_ap_minus_quiet-animals.raw_ap_minus_quiet
        animals["future_minus_half_excess"] = animals.future_contribution-.5*animals.excess_above_raw
        animals.to_csv(folder/"swap_animals.csv")
        effect = []
        for method,values in animals.groupby(level="method"):
            for name in [*swap_columns,"excess_above_raw","future_minus_half_excess"]:
                effect.append({"method":method,"endpoint":name,**interval(values[name])})
        pd.DataFrame(effect).to_csv(folder/"swap_means.csv",index=False)
    times = collect(folder,"latency")
    if not times.empty:
        cols = [c for c in times if c.endswith("_ms")]
        times.groupby(["subject","method"])[cols].median().to_csv(folder/"latency_animals.csv")
        times.groupby(["subject","method"])[cols].median().groupby("method").median().to_csv(folder/"latency_means.csv")
    response_timing(folder)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort",choices=("development","confirmation","confirmation_extra","audit"))
    summarise(parser.parse_args().cohort)
