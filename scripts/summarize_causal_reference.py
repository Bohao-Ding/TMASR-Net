"""Aggregate optical recordings and clean simulations without pooling seeds as samples."""
import argparse

import numpy as np
import pandas as pd

from run_causal_reference import OUT


def optical():
    source = OUT/"optical"
    def collect(name):
        return pd.concat([pd.read_csv(p) for p in sorted(source.glob(f"*/{name}.csv"))],ignore_index=True)
    keys = ["recording","method","seed"]
    images = collect("images").set_index(keys)
    whole = collect("whole_events")
    whole["fixed_mae_pct"] = 100*whole.fixed_relative_error.abs()
    whole["mobile_peak_mae_pct"] = 100*whole.signed_relative_peak_error.abs()
    cross = collect("cross_split_events")
    cross["cross_dff_mae"] = (cross.opposite_estimate_dff-cross.opposite_ref_dff).abs()
    cross["cross_dff_bias"] = cross.opposite_estimate_dff-cross.opposite_ref_dff
    w = whole.groupby(keys)
    c = cross.groupby(keys)
    fields = ["fixed_mae_pct","mobile_peak_mae_pct","peak_shift_ms"]
    details = images.join(w[fields].mean()).join(c[["cross_dff_mae","cross_dff_bias"]].mean())
    details["whole_events"] = w.size()
    details["cross_events"] = c.size()
    details.to_csv(source/"by_seed.csv")
    details.groupby(level=["recording","method"]).mean().to_csv(source/"summary.csv")


def simulation():
    source = OUT/"simulation"
    im = pd.read_csv(source/"images.csv")
    events = pd.read_csv(source/"events.csv")
    keys = ["noise","signal","photons","method","seed"]
    events["fixed_mae_pct"] = 100*events.fixed_relative_error.abs()
    events["signed_bias_pct"] = 100*events.fixed_relative_error
    events["abs_peak_shift_ms"] = events.peak_shift_ms.abs()
    fields = ["fixed_mae_pct","signed_bias_pct","peak_shift_ms","abs_peak_shift_ms"]
    im = im.set_index(keys).join(events.groupby(keys)[fields].mean())
    im = im[["psnr_db","ssim","rmse","observed_mse","trace_rmse",*fields]]
    independent = im.groupby(level=["noise","signal","method"]).mean()
    independent.to_csv(source/"signals.csv")
    independent.groupby(level=["noise","method"]).mean().to_csv(source/"summary.csv")
    rows = []
    rng = np.random.default_rng(4822)
    for noise, f in independent.groupby(level="noise"):
        base = f.xs("Past6",level="method").droplevel("noise")
        for method in ("Past6+current","Sym6","SingleGaussian"):
            d = f.xs(method,level="method").droplevel("noise")-base
            for metric in ("psnr_db","rmse","observed_mse","fixed_mae_pct","abs_peak_shift_ms"):
                x = d[metric].to_numpy()
                means = x[rng.integers(0,len(x),size=(20000,len(x)))].mean(1)
                rows.append({"noise":noise,"method":method,"control":"Past6","metric":metric,
                             "signals":len(x),"delta":x.mean(),"lo":np.quantile(means,.025),"hi":np.quantile(means,.975)})
    pd.DataFrame(rows).to_csv(source/"paired.csv",index=False)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group",choices=("optical","simulation"))
    {"optical":optical,"simulation":simulation}[parser.parse_args().group]()
