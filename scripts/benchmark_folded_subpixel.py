"""Check numerical equivalence and time the matched one-mean and folded deployments."""
import time
from copy import deepcopy

import numpy as np
import torch

from benchmark_spectral_cuda import pipeline
from benchmark_transient_improvement import Graph
from cuda_supplement_common import hardware, initialise, write_csv, write_json
from cuda_supplement_paired import map_reference
from deepinterpolation_improve.experiments.paper_evidence_v1.profiling import inference_copy
from deepinterpolation_improve.experiments.paper_evidence_v1.subpixel_deployment import SubpixelDeployment
from prepare_spectral_evidence import DATA, OUTPUT
from run_spectral_paired import RECORDS, prefix, spatial
from run_spectral_windows import MatchedCentres, architecture


def trained(record,name,w):
    model=architecture(name,w)
    model.load_state_dict(torch.load(OUTPUT/"windows"/record/"training"/f"w{w}"/name/"0/best.pt",weights_only=True)["model"])
    return model.eval()


@torch.inference_mode()
def run(record):
    area=DATA/"window_comparison"
    low,high=[np.load(area/f"{record}_{s}.npy",mmap_mode="r") for s in ("low","high")]
    info,pts,m=spatial(record)
    ref=map_reference(high[30:-30],info)
    scale=info["low_calibration_p99"]-info["low_calibration_p01"]
    prior=prefix(record,"low")
    mean,std=float(prior[:100].mean()),float(prior[:100].std())
    source=area/f"{record}_timing188.tif"
    y,x=np.mgrid[-4:5,-4:5]
    disk=x*x+y*y<=16
    yy=torch.tensor(pts[:,0,None]+m+y[disk],device="cuda")
    xx=torch.tensor(pts[:,1,None]+m+x[disk],device="cuda")
    times,checks=[],[]
    for w in (2,30):
        base=trained(record,"TMASR",w)
        fused=inference_copy(base,fold_subpixel=True).to(memory_format=torch.channels_last)
        control=SubpixelDeployment(base,fold_first=False).eval()
        offsets=(*range(-w,0),*range(1,w+1))
        host=(low[30+np.array(offsets)].astype(np.float32)-mean)/std
        example=torch.from_numpy(host).cuda()[None].contiguous(memory_format=torch.channels_last)
        original64,folded64=deepcopy(base).double(),deepcopy(fused).double()
        even,odd=[float((original64(q)-folded64(q)).abs().max()) for q in
                  (example[:,:,:64,:64].double(),example[:,:,:63,:61].double())]
        del original64,folded64
        group={"FullRes":trained(record,"FullRes",w),"TMASR":base,"OneMean":control,"Folded":fused}
        for model in group.values():
            model.half().to(memory_format=torch.channels_last)
        batch=MatchedCentres(low,mean,std,w)
        sumsq=largest=trace_max=0.
        ps_old=[]
        ps_new=[]
        position=0
        for inp,_ in batch.batches():
            old=base(inp.half())[:,0].float()
            new=fused(inp.half())[:,0].float()
            diff=new-old
            sumsq+=float(diff.square().sum(dtype=torch.float64))
            largest=max(largest,float(diff.abs().max()))
            trace_max=max(trace_max,float(diff[:,yy,xx].mean(-1).abs().max())*std)
            target=torch.as_tensor(ref[position:position+len(inp)],device="cuda")
            for value,tab in ((old,ps_old),(new,ps_new)):
                mse=(value[:,m:-m,m:-m]*std+mean-target).square().mean((1,2))
                tab.extend((10*torch.log10(scale**2/mse)).tolist())
            position+=len(inp)
        checks.append({"recording":record,"window":w,"centres":position,"double_even_max":even,"double_odd_max":odd,
                       "fp16_normalized_rmse":np.sqrt(sumsq/(position*low.shape[1]*low.shape[2])),
                       "fp16_normalized_max":largest,"fp16_max_roi_mean_change_au":trace_max,
                       "old_psnr":np.mean(ps_old),"folded_psnr":np.mean(ps_new),"mean_delta_psnr_db":np.mean(np.subtract(ps_new,ps_old))})
        del batch
        example=example.half()
        graphs,peaks={},{}
        for name,model in group.items():
            for _ in range(12):
                model(example)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before=torch.cuda.memory_allocated()
            model(example)
            torch.cuda.synchronize()
            peaks[name]=(torch.cuda.max_memory_allocated()-before)/2**20
            graphs[name]=Graph(model,example)
        for turn in range(5):
            order=list(group) if turn%2==0 else list(reversed(group))
            for name in order:
                for engine,fn in (("eager",group[name]),("graph",graphs[name])):
                    elapsed=[]
                    for _ in range(128):
                        start=time.perf_counter()
                        fn(example)
                        torch.cuda.synchronize()
                        elapsed.append((time.perf_counter()-start)*1000)
                    stream,_=pipeline(fn,source,offsets,mean,std,True)
                    times.append({"recording":record,"window":w,"method":name,"execution":engine,"round":turn+1,
                                  "forward_p50_ms":np.median(elapsed),"forward_p95_ms":np.quantile(elapsed,.95),
                                  "device_ring_ms":stream,"forward_incremental_mib":peaks[name]})
        del group,graphs
    out=OUTPUT/"folded"/record
    write_csv(out/"timing.csv",times)
    write_csv(out/"equivalence.csv",checks)
    print("folded",record,flush=True)


if __name__=="__main__":
    initialise()
    write_json(OUTPUT/"folded"/"protocol.json",{"hardware":hardware(),"training":"frozen matched seed-0 networks",
               "test_source":[5650,6450],"centres":740,"latency":"128 outputs, 5 alternating rounds, batch 1",
               "inputs":"FP16 performance; FP64 small even/odd same source crop for boundary equivalence"})
    for rec in RECORDS:
        run(rec)
