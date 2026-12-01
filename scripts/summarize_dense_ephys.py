"""Score fixed non-isolated activity bins in saved spike-timed predictions."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata

from run_causal_ephys import OUT
from run_spectral_ephys import response_levels
from run_spectral_paired import read_json
from summarize_causal_ephys import interval


def auc(ranks, labels):
    n, m = int(labels.sum()), int((~labels).sum())
    return (ranks[labels].sum()-n*(n+1)/2)/(n*m) if n and m else np.nan


def values(path):
    metadata = read_json(path.with_name("protocol.json"))
    tag = pd.read_csv(path.with_name("summary.csv")).iloc[0]
    f0 = metadata["raw_f0"]
    with np.load(path) as data:
        clock, ap = data["time"],data["spike_times"]
        start = clock[np.searchsorted(clock,clock[0]+.20)]
        bins = start+np.arange(int((clock[-1]-.15-start)/.1)+1)*.1
        count = np.diff(np.searchsorted(ap,np.r_[bins,bins[-1]+.1]))
        label = count>0
        offsets = np.unique(np.round(np.linspace(.15,.85,31)*len(label)).astype(int))
        for method in data.files[2:]:
            response = np.diff(response_levels(data[method],clock,bins),axis=1)[:,0]
            valid = np.isfinite(response)
            y, bins_ap = response[valid],count[valid]
            y_dff = y/f0 if f0 is not None and f0>0 else np.full(len(y),np.nan)
            ranks,label = rankdata(y),bins_ap>0
            shifted = [auc(ranks,np.roll(label,k)) for k in offsets]
            def level(mask):
                return float(y_dff[mask].mean()) if mask.any() else np.nan
            yield {"cohort":tag.cohort,"subject":tag.subject,"indicator":tag.indicator,"method":method,
                   "total_bins":len(y),"positive_bins":int(label.sum()),"multiple_ap_bins":int((bins_ap>=2).sum()),
                   "activity_auroc":auc(ranks,label),"shifted_auc_mean":np.mean(shifted),
                   "mean_zero_ap":level(bins_ap==0),"mean_one_ap":level(bins_ap==1),"mean_multiple_ap":level(bins_ap>=2)}


def main():
    for cohort in ("development","confirmation","audit"):
        out = OUT/cohort
        paths = sorted(out.glob("*/traces.npz"))
        if not paths:
            continue
        a = pd.DataFrame([row for path in paths for row in values(path)])
        a["one_minus_zero_dff"] = a.mean_one_ap-a.mean_zero_ap
        a["multiple_minus_zero_dff"] = a.mean_multiple_ap-a.mean_zero_ap
        a.to_csv(out/"dense_animals.csv",index=False)
        g = a.groupby("method")
        mean = g[["activity_auroc","shifted_auc_mean","one_minus_zero_dff","multiple_minus_zero_dff"]].mean()
        mean["animals"] = g.activity_auroc.count()
        mean[["total_bins","positive_bins","multiple_ap_bins"]] = g[["total_bins","positive_bins","multiple_ap_bins"]].sum()
        mean.to_csv(out/"dense_means.csv")
        paired = []
        for endpoint in ("activity_auroc","one_minus_zero_dff","multiple_minus_zero_dff"):
            p = a.pivot(index=["subject","indicator"],columns="method",values=endpoint)
            for ref in ("Raw","Past12","SingleGaussian","Sym12+current"):
                if ref in p:
                    paired.append({"endpoint":endpoint,"method":"Past12+current","reference":ref,
                                   **interval(p["Past12+current"]-p[ref])})
        pd.DataFrame(paired).to_csv(out/"dense_paired.csv",index=False)


if __name__=="__main__":
    main()
