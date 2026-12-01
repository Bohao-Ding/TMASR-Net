"""Aggregate repeated measurements by recording, animal, signal realization or film clip."""
import numpy as np
import pandas as pd

from prepare_spectral_evidence import OUTPUT


def gather(pattern):
    return pd.concat([pd.read_csv(p) for p in sorted(OUTPUT.glob(pattern))],ignore_index=True)


def dump(name,table):
    folder=OUTPUT/"summary"
    folder.mkdir(parents=True,exist_ok=True)
    table.reset_index().to_csv(folder/(name+".csv"),index=False)


def optical():
    im=gather("paired/*/test/images.csv")
    for stage in ("development_audit","test"):
        q=gather(f"paired/*/{stage}/split_events.csv")
        q["abs_error"]=(q.opposite_estimate_dff-q.opposite_ref_dff).abs()
        q["positive"]=q.opposite_ref_dff>0
        keys=["recording","method","training_seed"]
        g=q.groupby(keys)
        a=g[["selected_ref_dff","opposite_ref_dff","abs_error"]].sum()
        a["opposite_ratio"]=a.opposite_ref_dff/a.selected_ref_dff
        a["error_ratio"]=a.abs_error/a.selected_ref_dff
        a["n"]=g.size()
        a["positive_fraction"]=g.positive.mean()
        dump("split_"+stage,a.groupby(level=[0,1]).mean())
    e=gather("paired/*/test/events.csv")
    e["fixed_mae_pct"]=100*e.fixed_relative_error.abs()
    e["window_mae_pct"]=100*e.signed_relative_peak_error.abs()
    e["fixed_bias_pct"]=100*e.fixed_relative_error
    keys=["recording","method","training_seed"]
    a=im.groupby(keys)[["psnr_db","ssim","roi_mean_corr","roi_centred_rmse"]].mean()
    b=e.groupby(keys)[["fixed_mae_pct","window_mae_pct","fixed_bias_pct"]].mean()
    dump("paired",a.join(b).groupby(level=[0,1]).mean())
    rng=np.random.default_rng(6351)
    diffs=[]
    for rec,z in e.groupby("recording"):
        for endpoint in ("fixed_mae_pct","window_mae_pct"):
            x=z.groupby(["roi","frame","method"])[endpoint].mean().unstack()
            for method in ("Wide+colored","Wide+gaussian","Wide+protected","Wide+old5x5","FullRes"):
                delta=x[method]-x.Wide
                groups=delta.groupby(level=0).agg(["sum","count"])
                idx=rng.integers(0,len(groups),(5000,len(groups)))
                boot=groups["sum"].to_numpy()[idx].sum(1)/groups["count"].to_numpy()[idx].sum(1)
                diffs.append({"recording":rec,"endpoint":endpoint,"vs_Wide":method,"difference":delta.mean(),
                              "ci025":np.quantile(boot,.025),"ci975":np.quantile(boot,.975),
                              "rois_with_events":len(groups),"events":len(delta)})
    dump("paired_roi_uncertainty",pd.DataFrame(diffs).set_index("recording"))


def sims(name,path):
    im,e=gather(path+"/*/images.csv"),gather(path+"/*/events.csv")
    keys=["noise","signal","photons","method","seed"]
    e["fixed_mae_pct"]=100*e.fixed_relative_error.abs()
    e["window_mae_pct"]=100*e.window_relative_error.abs()
    fields=["fixed_mae_pct","window_mae_pct"]
    z=im.groupby(keys)[["psnr_db","ssim","trace_rmse"]].mean().join(e.groupby(keys)[fields].mean())
    sig=z.groupby(level=[0,1,3]).mean()
    dump(name,sig.groupby(level=[0,2]).mean())
    dump(name+"_signals",sig)


def ephys():
    z=gather("ephys/*/summary.csv")
    cols=["auroc","contrast_dff","quiet_sd","paired_event_mae_dff"]
    complete=z[z.auroc.notna()]
    dump("ephys_animals",z.set_index(["subject","indicator","method"]))
    dump("ephys_means",complete.groupby("method")[cols].mean())
    rng=np.random.default_rng(2731)
    terms=[]
    for endpoint in ("auroc","contrast_dff","quiet_sd"):
        p=complete.pivot(index=["indicator","subject"],columns="method",values=endpoint)
        for control in ("Raw","Wide","FullRes"):
            for method in ("Wide","FullRes","Wide+colored","Wide+protected","Mean4","TransferWide"):
                if method==control:
                    continue
                d=(p[method]-p[control]).dropna()
                samples=[]
                for _,v in d.groupby(level=0):
                    samples.append(rng.choice(v.to_numpy(),(5000,len(v)),replace=True))
                draw=np.concatenate(samples,axis=1).mean(1)
                terms.append({"endpoint":endpoint,"method":method,"control":control,"mean_delta":d.mean(),
                              "lo":np.quantile(draw,.025),"hi":np.quantile(draw,.975),"increased_animals":sum(d>0),
                              "animals":len(d)})
    dump("ephys_animal_uncertainty",pd.DataFrame(terms).set_index("endpoint"))


def readouts():
    im,e=gather("readout/paired/*/images.csv"),gather("readout/paired/*/events.csv")
    z=e.assign(fixed_mae_pct=100*e.fixed_relative_error.abs()).groupby(["record","method","seed"]).fixed_mae_pct.mean()
    a=im.groupby(["record","method","seed"])[["psnr_db","roi_pixels_psnr","trace_corr","max_readout_delta_raw","support_ratio"]].mean()
    dump("readout_paired",a.join(z).groupby(level=[0,1]).mean())
    v=gather("readout/ephys/*/scores.csv")
    dump("readout_ephys",v.set_index(["subject","neuropil_beta","method"]))


def windows():
    im,e=gather("windows/*/images_seed*.csv"),gather("windows/*/events_seed*.csv")
    e["fixed_mae_pct"]=e.fixed_relative_error.abs()*100
    e["window_mae_pct"]=e.signed_relative_peak_error.abs()*100
    keys=["recording","window","method","seed"]
    z=im.groupby(keys)[["psnr_db","ssim","roi_corr"]].mean().join(e.groupby(keys)[["fixed_mae_pct","window_mae_pct"]].mean())
    dump("windows",z.groupby(level=[0,1,2]).mean())
    dump("windows_seeds",z)


def video():
    v=gather("video/results.csv")
    per=v.groupby(["film","sigma_8bit","clip","method"])[["psnr_db","ssim","increment_rmse"]].mean()
    dump("video",per.groupby(level=[0,1,3]).mean())
    dump("video_clips",per)


def timing():
    t=gather("timing/*/timing.csv")
    cols=["parameters","cost_conv_gflops","fft_pairs","eager_peak_extra_mib","forward_p50_ms","forward_p95_ms",
          "host_ring_ms","device_ring_ms","normalized_fp16_vs_fp32_rmse_first","graph_max_difference","ring_max_difference_3_frames"]
    dump("timing",t.groupby(["recording","window","method","execution"])[cols].median())


def native():
    a=gather("native*/*/images.csv").set_index(["recording","method"])
    e=gather("native*/*/events.csv")
    e["fixed_mae_pct"]=100*e.fixed_relative_error.abs()
    e["window_mae_pct"]=100*e.signed_relative_peak_error.abs()
    s=e.groupby(["recording","method"])[["fixed_mae_pct","window_mae_pct"]].mean()
    s["events"]=e.groupby(["recording","method"]).size()
    dump("native",a.join(s))


def folded():
    a=gather("folded/*/timing.csv")
    cols=["forward_p50_ms","forward_p95_ms","device_ring_ms","forward_incremental_mib"]
    dump("folded_timing",a.groupby(["recording","window","method","execution"])[cols].median())
    dump("folded_equivalence",gather("folded/*/equivalence.csv").set_index(["recording","window"]))


def long_controls():
    keys=["recording","method","seed"]
    a=gather("long_control/*/images.csv").set_index(keys)
    e=gather("long_control/*/events.csv")
    e["fixed_mae_pct"]=100*e.fixed_relative_error.abs()
    e["window_mae_pct"]=100*e.signed_relative_peak_error.abs()
    s=e.groupby(keys)[["fixed_mae_pct","window_mae_pct"]].mean()
    s["events"]=e.groupby(keys).size()
    values=a.join(s)
    dump("long_control_seeds",values)
    dump("long_control",values.groupby(level=["recording","method"]).mean(numeric_only=True))


def external_transfer():
    animals=gather("ephys_transfer/*/summary.csv")
    dump("transfer_animals",animals.set_index(["cohort","subject","indicator","method"]))
    s=animals.groupby(["cohort","method"])
    table=s[["auroc","contrast_dff","quiet_sd","event_mae_raw"]].mean()
    table["animals"]=s.subject.nunique()
    table["animals_with_events"]=s.events.apply(lambda counts: (counts>0).sum())
    table["animals_with_quiet"]=s.quiet.apply(lambda counts: (counts>0).sum())
    table["animals_with_auroc"]=s.auroc.count()
    table[["spikes","quiet"]]=s[["events","quiet"]].sum()
    dump("transfer",table)
    changes=[]
    for (cohort,group) in animals.groupby("cohort"):
        for metric in ("auroc","contrast_dff"):
            values=group.pivot(index="subject",columns="method",values=metric)
            for method,control in (("T60","Raw"),("T4","Raw"),("T60","T4"),
                                   ("T60+colored","T60"),("T60+gaussian","T60"),("T60+gaussian","Raw")):
                delta=(values[method]-values[control]).dropna()
                leave_one=(delta.sum()-delta)/(len(delta)-1) if len(delta)>1 else pd.Series(dtype=float)
                changes.append({"cohort":cohort,"endpoint":metric,"method":method,"control":control,
                                "animals":len(delta),"mean_delta":delta.mean(),"increased":int((delta>0).sum()),
                                "leave_one_mean_min":leave_one.min(),"leave_one_mean_max":leave_one.max()})
    dump("transfer_paired",pd.DataFrame(changes).set_index(["cohort","endpoint","method","control"]))


def transfer_levels():
    """Decompose the saved spike-minus-quiet scores without rerunning a model."""
    from run_spectral_ephys import response_levels
    from run_spectral_paired import read_json

    rows=[]
    support_rows=[]
    for path in sorted(OUTPUT.glob("ephys_transfer/*/summary.csv")):
        methods=pd.read_csv(path)
        reference=methods.set_index("method").contrast_dff
        meta=read_json(path.with_name("freeze.json"))
        f0=meta["raw_f0"]
        if f0 is None or f0<=0 or reference.isna().all():
            continue
        events=pd.read_csv(path.with_name("events.csv")).query("method == 'Raw'")
        ap=events.loc[events.window=="AP","time"].to_numpy()
        quiet=events.loc[events.window=="quiet","time"].to_numpy()
        with np.load(path.with_name("traces.npz")) as arrays:
            time=arrays["time"]
            all_spikes=arrays["spike_times"]
            def count_support_spikes(stamps):
                left=np.searchsorted(all_spikes,stamps-.45,side="left")
                right=np.searchsorted(all_spikes,stamps+.40,side="right")
                return right-left
            clear_ap=ap[count_support_spikes(ap)==1]
            clear_quiet=quiet[count_support_spikes(quiet)==0]
            for row in methods.itertuples():
                trace=arrays[row.method]
                low,high=[response_levels(trace,time,t).mean(axis=0)/f0 for t in (quiet,ap)]
                pre,post=high-low
                rows.append({"cohort":row.cohort,"subject":row.subject,"indicator":row.indicator,
                             "method":row.method,"pre_ap_minus_quiet":pre,"post_ap_minus_quiet":post,
                             "contrast_dff":post-pre,"difference_from_frozen_contrast":post-pre-reference[row.method]})
                clear_pre=clear_post=np.nan
                if clear_ap.size and clear_quiet.size:
                    low,high=[response_levels(trace,time,t).mean(axis=0)/f0 for t in (clear_quiet,clear_ap)]
                    clear_pre,clear_post=high-low
                support_rows.append({"cohort":row.cohort,"subject":row.subject,"method":row.method,
                                     "clear_spikes":len(clear_ap),"clear_quiet":len(clear_quiet),
                                     "pre_ap_minus_quiet":clear_pre,"post_ap_minus_quiet":clear_post,
                                     "contrast_dff":clear_post-clear_pre})
    frame=pd.DataFrame(rows).set_index(["cohort","subject","indicator","method"])
    dump("transfer_levels_animals",frame)
    components=frame[["pre_ap_minus_quiet","post_ap_minus_quiet","contrast_dff"]]
    means=components.groupby(level=["cohort","method"]).mean()
    native=means.xs("Raw",level="method")
    delta=means.sub(native,level="cohort")
    means=means.join(delta.add_suffix("_delta_vs_raw"))
    dump("transfer_levels",means)
    dump("transfer_clear_support",pd.DataFrame(support_rows).set_index(["cohort","subject","method"]))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    steps={"optical":optical,"simulation":lambda:sims("simulation","simulation"),"ephys":ephys,"readouts":readouts,
           "readout_sim":lambda:sims("readout_simulation","readout/simulation"),"windows":windows,"video":video,
           "timing":timing,"native":native,"folded":folded,"long_control":long_controls,"transfer":external_transfer,
           "transfer_levels":transfer_levels}
    parser.add_argument("sections",nargs="*")
    for key in parser.parse_args().sections or steps:
        steps[key]()
