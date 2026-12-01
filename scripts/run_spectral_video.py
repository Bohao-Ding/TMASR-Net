"""Zero-shot transfer of Sintel-calibrated reconstructions to three licensed films."""
import numpy as np
import torch
import torch.nn.functional as F

from cuda_supplement_common import OUTPUT as PRIOR, SEEDS, hardware, image_metrics, initialise, model_for, predict, write_csv, write_json
from prepare_spectral_evidence import DATA, OUTPUT
from run_cuda_supplement_video import FILMS, NOISE_SD, add_noise, extract, increment_rmse
from run_spectral_paired import VARIANTS, bases, read_json
from run_transient_improvement import OUTPUT as EARLIER
from run_transient_video import check_intervals
from spectral_innovation import fit_spectra, gain_map, pool_spectra, reconstruct


def spatial_gaussian(noisy,sigma):
    axis=torch.arange(-6,7,device="cuda")
    k=torch.softmax(-axis.square()/(2*sigma*sigma),0)
    image=torch.as_tensor(noisy,device="cuda")[:,None]
    result=F.conv2d(F.pad(image,(6,6,0,0),mode="reflect"),k.view(1,1,1,13))
    result=F.conv2d(F.pad(result,(0,0,6,6),mode="reflect"),k.view(1,1,13,1))
    return result[:,0].cpu().numpy(),float(k[6].square())


def main():
    initialise()
    prior=PRIOR/"video"
    folder=OUTPUT/"video"
    FILMS["Spring"]=str(DATA/"Spring.webm")
    spec=read_json(prior/"protocol.json")
    mean,std=spec["normalization_from_noisy_training_clips_only"]
    calibration=extract("Sintel",(.47,.57),4,"calibration")
    check_intervals([i for i,_ in calibration],spec["training_and_validation_clips"])
    models={}
    for name,seed in bases():
        model=None
        if name!="Mean4":
            arch="TMASR" if name=="Wide" else name
            model=model_for(arch)
            model.load_state_dict(torch.load(prior/arch/str(seed)/"best.pt",weights_only=True)["model"])
            model.eval()
        models[name,seed]=model
    fits,bandwidths={},{}
    rng=np.random.default_rng(615781)
    for sd in NOISE_SD:
        low=[add_noise(y,sd,rng) for _,y in calibration]
        risks={}
        for sigma in (.5,.8,1.2,1.8):
            errors=[]
            for y in low:
                sm,tr=spatial_gaussian(y,sigma)
                errors.append(np.mean((sm[:,6:-6,6:-6]-y[:,6:-6,6:-6])**2)-sd**2+2*sd**2*tr)
            risks[sigma]=float(np.mean(errors))
        bandwidths[sd]=min(risks,key=risks.get)
        for (name,seed),model in models.items():
            vals=[fit_spectra(y,predict(y,mean,std,model)) for y in low]
            fits[name,seed,sd]=pool_spectra(vals)
    write_json(folder/"freeze.json",{"hardware":hardware(),"calibration":[i for i,_ in calibration],
               "gains":{f"{n}:{s}:{sd}":v for (n,s,sd),v in fits.items()},"sigma_sure":bandwidths,
               "films":["Spring","BigBuckBunny","TearsOfSteel"],"selection_fractions":np.linspace(.10,.88,7).tolist()})
    used=read_json(prior/"held_out_clips.json")+read_json(EARLIER/"video"/"test_clips.json")
    test=[]
    for film in ("Spring","BigBuckBunny","TearsOfSteel"):
        excluded=[(r["first_frame"],r["first_frame"]+r["frames"]) for r in used if r["film"]==film]
        boundaries=np.linspace(.10,.88,7)
        for left,right in zip(boundaries[:-1],boundaries[1:]):
            try:
                test.extend(extract(film,(left,right),1,"confirmation",candidate_density=30,excluded=excluded))
            except RuntimeError as e:
                if "extracted 0 of 1" not in str(e):
                    raise
                print(film,"no eligible shot in",left,right,flush=True)
    check_intervals([i for i,_ in test],used)
    write_json(folder/"test_clips.json",[i for i,_ in test])
    rng=np.random.default_rng(615801)
    rows=[]
    for info,clean in test:
        for sd in NOISE_SD:
            low=add_noise(clean,sd,rng)
            target,raw=clean[2:-2],low[2:-2]
            def score(name,seed,p):
                rows.append({**info,"sigma_8bit":round(sd*255),"method":name,"seed":seed,
                             **image_metrics(p,target,1.),"increment_rmse":increment_rmse(p,target)})
            score("Raw",-1,raw)
            score("SingleGaussianSURE",-1,spatial_gaussian(raw,bandwidths[sd])[0])
            for (name,seed),model in models.items():
                base=predict(low,mean,std,model)
                score(name,seed,base)
                for kind in VARIANTS[name]:
                    if kind=="optical":
                        continue
                    g=gain_map(base.shape[1:],fits[name,seed,sd],kind)
                    score(name+"+"+kind,seed,reconstruct(raw,base,g))
        print(info["clip"],flush=True)
    write_csv(folder/"results.csv",rows)


if __name__=="__main__":
    main()
