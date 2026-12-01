"""Clean-reference checks of frequency gains with independent signal and noise draws."""
import numpy as np
import torch

from cuda_supplement_common import SEEDS, hardware, image_metrics, initialise, predict, write_csv, write_json
from prepare_spectral_evidence import OUTPUT
from run_spectral_paired import bases
from run_transient_simulation import CONDITIONS, PEAKS, movies
from spectral_innovation import apply_gain, fit_spectra, gain_map, pool_spectra, reconstruct

CALIBRATION = range(781,787)
TEST = range(801,813)
VARIANTS = {"Wide":("colored","white","protected","gaussian","optical"),
            "FullRes":("colored","protected"),"Mean4":("colored","protected")}


def pulse_gain(fit,kind):
    yy,xx = torch.meshgrid(torch.arange(-32,32,device="cuda"),torch.arange(-32,32,device="cuda"),indexing="ij")
    widths = (.6,1.5,3.,5.)
    spot = torch.stack([torch.exp(-(xx*xx+yy*yy)/(2*w*w)) for w in widths])
    result = apply_gain(spot,torch.zeros_like(spot),gain_map((64,64),fit,kind))
    return zip(widths,((result*spot).sum((1,2))/spot.square().sum((1,2))).tolist())


def measure(estimate, movie, projection, field):
    flat = torch.as_tensor(estimate,device="cuda").flatten(1)
    estimated = (flat @ projection.T).cpu().numpy()
    ref = movie["clean_traces"].T[2:-2]
    image = {**field,**image_metrics(estimate,movie["clean"][2:-2],1.),
             "trace_rmse":float(np.sqrt(np.mean((estimated[:,:ref.shape[1]]-ref)**2)))}
    rows=[]
    for e in movie["events"]:
        c, t = e["cell"], e["frame"]-2
        pre, peak = slice(t-8,t-3), slice(t-2,t+3)
        r = ref[:,c]-np.median(ref[pre,c])
        p = estimated[:,c]-np.median(estimated[pre,c])
        idx = t-2+int(r[peak].argmax())
        truth = r[idx]
        if truth<=1e-4:
            continue
        rows.append({**field, **e, "reference_amplitude":truth,"fixed_relative_error":(p[idx]-truth)/truth,
                     "window_relative_error":(p[peak].max()-truth)/truth,
                     "area_error":float((p[t-2:t+11]-r[t-2:t+11]).sum())})
    return image,rows


def main():
    initialise()
    root=OUTPUT/"simulation"
    training=np.concatenate([m["noisy"] for _,_,m in movies((100,101,102))])
    mean,std=float(training.mean()),float(training.std())
    # Simulation and paired records use the same local training layout apart from the record subfolder.
    from cuda_supplement_common import OUTPUT as prior, model_for
    models={}
    for name,seed in bases():
        model=None
        if name!="Mean4":
            arch="TMASR" if name=="Wide" else name
            model=model_for(arch)
            model.load_state_dict(torch.load(prior/"simulation"/arch/str(seed)/"best.pt",weights_only=True)["model"])
            model.eval()
        models[name,seed]=model
    for condition in CONDITIONS:
        fits={}
        for (name,seed),model in models.items():
            by_peak={peak:[] for peak in PEAKS}
            for _,peak,movie in movies(CALIBRATION,condition):
                base=predict(movie["noisy"],mean,std,model)
                by_peak[peak].append(fit_spectra(movie["noisy"],base,movie["clean"][2:-2]))
            for peak,values in by_peak.items():
                fits[name,seed,peak]=pool_spectra(values)
        write_json(root/condition/"freeze.json",{"hardware":hardware(),"calibration":list(CALIBRATION),
                   "test":list(TEST),"gains":{f"{n}:{s}:{p}":v for (n,s,p),v in fits.items()}})
        images,events,impulses=[],[],[]
        for (name,seed,peak),f in fits.items():
            for kind in VARIANTS[name]:
                for width,gain in pulse_gain(f,kind):
                    impulses.append({"noise":condition,"method":name+"+"+kind,"seed":seed,"photons":peak,
                                     "spot_sigma_px":width,"gain":gain})
        for signal,peak,movie in movies(TEST,condition):
            fp=movie["footprints"].reshape(len(movie["footprints"]),-1).T
            design=np.column_stack((fp,np.ones(len(fp))))
            projection=torch.as_tensor(np.linalg.pinv(design,rcond=1e-6),device="cuda",dtype=torch.float32)
            field={"noise":condition,"signal":signal,"photons":peak}
            def score(name,seed,restored):
                a,b=measure(restored,movie,projection,{**field,"method":name,"seed":seed})
                images.append(a)
                events.extend(b)
            low=movie["noisy"]
            score("Raw",-1,low[2:-2])
            for (name,seed),model in models.items():
                base=predict(low,mean,std,model)
                score(name,seed,base)
                for kind in VARIANTS[name]:
                    gain=gain_map(low.shape[1:],fits[name,seed,peak],kind)
                    score(name+"+"+kind,seed,reconstruct(low[2:-2],base,gain))
        write_csv(root/condition/"images.csv",images)
        write_csv(root/condition/"events.csv",events)
        write_csv(root/condition/"impulse.csv",impulses)
        print(condition,len(images),"movie-method rows",flush=True)


if __name__=="__main__":
    main()
