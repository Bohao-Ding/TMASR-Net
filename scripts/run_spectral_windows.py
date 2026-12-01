"""Train both manuscript window lengths on identical eligible target frames."""
import argparse

import numpy as np
import torch

from cuda_supplement_common import MovieBatch, SEEDS, VARIANTS, hardware, image_metrics, initialise, train_model, write_csv, write_json
from cuda_supplement_paired import event_scores, map_reference, project, reference_events
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant
from prepare_spectral_evidence import DATA, OUTPUT
from run_spectral_paired import RECORDS, event_readout, prefix, spatial

FIRST, LAST = 5650,6450
WINDOWS = (2,30)
NAMES = ("TMASR","FullRes")


class MatchedCentres(MovieBatch):
    def __init__(self, clip, mean, std, w):
        super().__init__([clip],mean,std,(*range(-w,0),*range(1,w+1)))
        self.centres=torch.arange(30,len(clip)-30,device="cuda")


def architecture(name,w):
    return create_variant(VARIANTS[name],2*w).cuda().to(memory_format=torch.channels_last)


def run(record,seed):
    out=OUTPUT/"windows"/record
    early=prefix(record,"low")
    mean,std=float(early[:100].mean()),float(early[:100].std())
    info,points,m=spatial(record)
    models={}
    for w in WINDOWS:
        tr=MatchedCentres(early[:900],mean,std,w)
        val=MatchedCentres(early[900:1200],mean,std,w)
        for name in NAMES:
            models[name,w]=train_model(name,seed,tr,val,50,out/"training"/f"w{w}"/name/str(seed),
                                       factory=lambda:architecture(name,w))
        del tr,val
    area=DATA/"window_comparison"
    low,high=[np.load(area/f"{record}_{s}.npy",mmap_mode="r") for s in ("low","high")]
    ref=map_reference(high[30:-30],info)
    ref_trace=project(ref,points)
    cal=map_reference(prefix(record,"high")[900:1200],info)
    events=list(reference_events(ref_trace,project(cal,points)))
    truth=event_readout(ref_trace,events)
    images,rows=[],[]
    black=info["low_calibration_p01"]
    scale=info["low_calibration_p99"]-black
    for w in WINDOWS:
        batch=MatchedCentres(low,mean,std,w)
        for name in (*NAMES,"Mean"):
            results=[]
            with torch.inference_mode():
                for x,_ in batch.batches():
                    y=x.mean(1) if name=="Mean" else models[name,w](x)[:,0]
                    results.append((y*std+mean).cpu().numpy())
            prediction=np.concatenate(results)[:,m:-m,m:-m]
            del results
            field={"recording":record,"window":w,"method":name,"seed":seed}
            p=project(prediction,points)
            image=image_metrics(prediction-black,ref-black,scale)
            images.append({**field,**image,"roi_corr":np.mean([np.corrcoef(a,b)[0,1] for a,b in zip(p.T,ref_trace.T)])})
            items=event_scores(p,ref_trace,events,field,FIRST+30)
            for row,x,y in zip(items,event_readout(p,events),truth):
                row["fixed_relative_error"]=(x-y)/y
            rows.extend(items)
    write_csv(out/f"images_seed{seed}.csv",images)
    write_csv(out/f"events_seed{seed}.csv",rows)
    print("windows",record,seed,len(events),"events",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,default=SEEDS)
    args=parser.parse_args()
    initialise()
    write_json(OUTPUT/"windows"/"protocol.json",{"hardware":hardware(),"windows":WINDOWS,"source":[FIRST,LAST],
               "train_centres":[30,870],"validation_centres":[930,1170],"test_centres":[FIRST+30,LAST-30],
               "records":RECORDS,"epochs":50,"seeds":SEEDS})
    for seed in args.seeds:
        for record in RECORDS:
            run(record,seed)
