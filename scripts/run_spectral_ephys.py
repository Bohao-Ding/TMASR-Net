"""Evaluate registered DANDI movies using independently timed cell-attached spikes."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import rankdata

from cuda_supplement_common import MovieBatch, hardware, initialise, predict, train_model, write_csv, write_json
from prepare_spectral_evidence import DATA, OUTPUT
from run_spectral_paired import network, read_json
from spectral_innovation import fit_spectra, gain_map, reconstruct

HEADS={"Wide":("colored","protected","gaussian"),"FullRes":("colored","protected"),
       "Mean4":("colored","protected"),"TransferWide":("colored",)}


def weights(mask):
    indices=np.nonzero(mask)
    values=mask[indices].astype(np.float64)
    return indices,values/values.sum()


def fluorescence(movie,roi,neuropil):
    def project(mask):
        (x,y),w=mask
        return movie[:,x,y].astype(np.float64) @ w
    return project(roi)-0.8*project(neuropil)


def source_spikes(file, sweep):
    table = file["analysis/responses"]
    recording = file[f"acquisition/loose seal recording for movie {sweep}"]
    selected = [file[row["timeseries"]].name == recording.name for row in table["response"][:]]
    return np.sort(table["ap_time"][:][np.asarray(selected, dtype=bool)].astype(float))


def windows(spikes,time):
    early,late=time[0]+.4,time[-1]-.25
    pulses=[]
    for i,t in enumerate(spikes):
        if early<=t<=late and (i==0 or t-spikes[i-1]>.4) and (i+1==len(spikes) or spikes[i+1]-t>.25):
            pulses.append(t)
    quiet=[t for t in np.arange(early,late,.65) if np.searchsorted(spikes,t+.25,side="right")==np.searchsorted(spikes,t-.4)]
    return np.asarray(pulses),np.asarray(quiet)


def response_levels(trace,time,centres):
    levels=[]
    for t in centres:
        a,b,c,d=np.searchsorted(time,t+np.array([-.2,-.04,.025,.15]))
        levels.append((trace[a:b].mean() if b>a else np.nan,
                       trace[c:d].mean() if d>c else np.nan))
    return np.asarray(levels).reshape(-1,2)


def responses(trace,time,centres,f0):
    levels = response_levels(trace,time,centres)
    return (levels[:,1]-levels[:,0])/f0


def evaluate(asset):
    source=DATA/"dandi"/Path(asset["path"]).name
    out=OUTPUT/"ephys"/asset["subject"]
    if (out/"summary.csv").exists():
        return
    with h5py.File(source,"r",rdcc_nbytes=160*1024**2) as f:
        ac=f["acquisition"]
        sweep=sorted(int(key.rsplit(" ",1)[-1]) for key in ac if key.startswith("Registered movie ") and
                     f"ophys of movie {key.rsplit(' ',1)[-1]}" in f["processing"])[0]
        group=f[f"processing/ophys of movie {sweep}"]
        segment=group["ImageSegmentation/MovieSegmentation"]
        recorded=np.flatnonzero(segment["recorded_with_ephys"][:])
        if len(recorded)!=1:
            raise ValueError(f"{source.name}: {len(recorded)} ephys-marked ROIs")
        r=int(recorded[0])
        roi,neuropil=[weights(segment[name][r]) for name in ("image_mask","neuropil_mask")]
        movie=ac[f"Registered movie {sweep}/data"]
        timestamps=group["Fluorescence/RoiResponseSeries/timestamps"][:]
        n=len(movie)
        v,c,t=int(.2*n),int(.3*n),n//2
        tr=movie[:min(900,v)]
        val=movie[v:min(v+300,c)]
        calibration=movie[c:min(c+300,t)]
        mean,std=float(tr[:100].mean()),float(tr[:100].std())
        training=MovieBatch([tr],mean,std)
        validation=MovieBatch([val],mean,std)
        models={name:train_model("TMASR" if name=="Wide" else name,0,training,validation,15,out/"training"/name)
                for name in ("Wide","FullRes")}
        del training,validation
        models.update(Mean4=None,TransferWide=network("mouse_04","Wide",0))
        fits={}
        for name in models:
            if name=="TransferWide":
                fits[name]=read_json(OUTPUT/"paired"/"mouse_04"/"freeze.json")["fits"]["Wide:0"]
            else:
                base=predict(calibration,mean,std,models[name])
                fits[name]=fit_spectra(calibration,base)
        f0=float(np.percentile(fluorescence(calibration,roi,neuropil),20))
        if f0<=0:
            raise ValueError(f"{source.name}: nonpositive native calibration F0 {f0}")
        write_json(out/"freeze.json",{"hardware":hardware(),"asset_id":asset["asset_id"],"indicator":asset["indicator"],
                   "source":asset["path"],"sweep":sweep,"recorded_roi":r,"movie_shape":list(movie.shape),
                   "roi_pixels":len(roi[1]),"neuropil_pixels":len(neuropil[1]),"calibration_f0":f0,
                   "training":[0,len(tr)],"validation":[v,v+len(val)],"calibration":[c,c+len(calibration)],
                   "test_source":[t,n],"normalization":[mean,std],"fits":fits})
        gains={(name,k):gain_map(movie.shape[1:],fits[name],k) for name in models for k in HEADS[name]}
        traces={"Raw":[]}
        for name in models:
            for label in (name,*(name+"+"+k for k in HEADS[name])):
                traces[label]=[]
        for first in range(t+2,n-2,610):
            stop=min(first+610,n-2)
            block=movie[first-2:stop+2]
            raw=block[2:-2]
            traces["Raw"].append(fluorescence(raw,roi,neuropil))
            for name,model in models.items():
                base=predict(block,mean,std,model)
                traces[name].append(fluorescence(base,roi,neuropil))
                for k in HEADS[name]:
                    output=reconstruct(raw,base,gains[name,k])
                    traces[name+"+"+k].append(fluorescence(output,roi,neuropil))
        traces={name:np.concatenate(parts) for name,parts in traces.items()}
        time=timestamps[t+2:n-2]
        archive=(group["Fluorescence/RoiResponseSeries/data"][r,t+2:n-2]-
                 .8*group["Fluorescence/NeuropilResponseSeries/data"][r,t+2:n-2])
        ap=source_spikes(f,sweep)
    spikes,quiet=windows(ap,time)
    field={"subject":asset["subject"],"indicator":asset["indicator"],"sweep":sweep}
    native_spikes=responses(traces["Raw"],time,spikes,f0)
    native_quiet=responses(traces["Raw"],time,quiet,f0)
    results,individual,waveforms=[],[],[]
    grid=np.arange(-.20,.401,.01)
    for name,trace in traces.items():
        ev,qt=responses(trace,time,spikes,f0),responses(trace,time,quiet,f0)
        n1,n0=len(ev),len(qt)
        auc=None
        if n1 and n0:
            auc=(rankdata(np.r_[ev,qt])[:n1].sum()-n1*(n1+1)/2)/(n1*n0)
        results.append({**field,"method":name,"events":n1,"quiet":n0,"auroc":auc,
                        "mean_spike_dff":float(ev.mean()) if n1 else None,"mean_quiet_dff":float(qt.mean()) if n0 else None,
                        "contrast_dff":float(ev.mean()-qt.mean()) if n1 and n0 else None,
                        "quiet_sd":float(qt.std()) if n0 else None,
                        "paired_event_mae_dff":float(np.mean(np.abs(ev-native_spikes))) if n1 else None,
                        "baseline_variation_dff":float(np.std(trace)/f0)})
        for label,centres,values,raw_values in (("AP",spikes,ev,native_spikes),("quiet",quiet,qt,native_quiet)):
            for stamp,value,native in zip(centres,values,raw_values):
                individual.append({**field,"method":name,"window":label,"time_s":stamp,"response_dff":value,"native_dff":native})
        if n1:
            # Longer plotting traces require observations throughout [-.2,.4].
            usable=spikes[spikes+.4<=time[-1]]
            if len(usable):
                waves=np.stack([np.interp(stamp+grid,time,trace) for stamp in usable])
                waves=(waves-waves[:,(grid>=-.2)&(grid<-.04)].mean(1,keepdims=True))/f0
                for lag,value in zip(grid,waves.mean(0)):
                    waveforms.append({**field,"method":name,"lag_s":lag,"mean_dff":value,"events":len(usable)})
    delta=traces["Raw"]-archive
    write_json(out/"alignment.json",{"native_vs_packaged_corr":float(np.corrcoef(traces["Raw"],archive)[0,1]),
               "native_vs_packaged_rmse":float(np.sqrt(np.mean(delta*delta))),
               "packaged_trace_sd":float(archive.std()),"first_scored_time_s":float(time[0]),
               "last_scored_time_s":float(time[-1]),"fps":float(1/np.median(np.diff(time))),
               "spikes_within_test":int(((ap>=time[0])&(ap<=time[-1])).sum()),"isolated":len(spikes),"quiet":len(quiet)})
    np.savez_compressed(out/"traces.npz",time=time,archive=archive,spike_times=ap,**traces)
    if individual:
        write_csv(out/"events.csv",individual)
    if waveforms:
        write_csv(out/"waveforms.csv",waveforms)
    write_csv(out/"summary.csv",results)
    print(asset["subject"],asset["indicator"],len(time),"frames",len(spikes),"events",len(quiet),"quiet",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subjects",nargs="*")
    args=parser.parse_args()
    initialise()
    catalog=json.loads((OUTPUT/"dandi_assets.json").read_text(encoding="utf-8"))
    for item in catalog["assets"]:
        if not args.subjects or item["subject"] in args.subjects:
            evaluate(item)
