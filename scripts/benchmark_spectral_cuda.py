"""Time matched CUDA execution and the complete, warm local TIFF reader."""
import time

import numpy as np
import tifffile
import torch
from torch import nn

from benchmark_transient_improvement import Graph
from cuda_supplement_common import hardware, initialise, write_csv, write_json
from deepinterpolation_improve.experiments.paper_evidence_v1.profiling import conv_profile
from prepare_spectral_evidence import DATA, OUTPUT
from run_spectral_paired import RECORDS, read_json, spatial
from run_spectral_windows import architecture
from spectral_innovation import apply_gain, gain_map


class Correction(nn.Module):
    def __init__(self,net,gain,margin):
        super().__init__()
        self.net=net
        self.register_buffer("gain",gain)
        self.margin=margin

    def forward(self,x):
        p=self.net(x[:,:-1].contiguous(memory_format=torch.channels_last))[:,0].float()
        m=self.margin
        out=p.clone()
        out[:,m:-m,m:-m]=apply_gain(x[:,-1,m:-m,m:-m].float(),p[:,m:-m,m:-m],self.gain)
        return out[:,None]


def pipeline(call,tiff,offsets,mean,std,device_ring):
    width=max(offsets)
    begin, end=30-width, 30+128+width
    first=time.perf_counter()
    host={}
    snapshots=[]
    with tifffile.TiffFile(tiff) as f:
        shape=f.pages[0].shape
        ring_len=2*width+1
        if device_ring:
            ring=torch.empty((ring_len,*shape),dtype=torch.float16,device="cuda")
            index=torch.tensor([[(phase-width+o)%ring_len for o in offsets] for phase in range(ring_len)],device="cuda")
        for i in range(begin,end):
            page=f.pages[i].asarray()
            if device_ring:
                ring[i%ring_len].copy_(torch.from_numpy(((page.astype(np.float32)-mean)/std).astype(np.float16)))
            else:
                host[i]=page
            if i-begin<2*width:
                continue
            if device_ring:
                x=ring.index_select(0,index[i%ring_len])[None]
            else:
                raw=np.stack([host[i-width+o] for o in offsets])
                x=torch.from_numpy(((raw.astype(np.float32)-mean)/std).astype(np.float16))[None].cuda()
                del host[i-2*width]
            y=call(x.contiguous(memory_format=torch.channels_last)).float().cpu().numpy()*std+mean
            if i-width in (30,93,157):
                snapshots.append(y.copy())
    return (time.perf_counter()-first)*1000/128,np.stack(snapshots)


@torch.inference_mode()
def run(record):
    folder=OUTPUT/"timing"/record
    folder.mkdir(parents=True,exist_ok=True)
    movie=np.load(DATA/"window_comparison"/f"{record}_low.npy",mmap_mode="r")[:188]
    source=DATA/"window_comparison"/f"{record}_timing188.tif"
    tifffile.imwrite(source,movie,photometric="minisblack")
    frozen=read_json(OUTPUT/"paired"/record/"freeze.json")
    mean,std=frozen["normalization"]
    margin=spatial(record)[2]
    jobs=[]
    for w in (2,30):
        for name in ("TMASR","FullRes"):
            base=name if name=="FullRes" else "Wide"
            for head in (("","colored") if w==2 else ("",)):
                offsets=(*range(-w,0),*range(1,w+1),*((0,) if head else ()))
                if head:
                    # These gains belong to the frozen four-frame model from the spectral experiment.
                    from run_spectral_paired import network
                    net=network(record,base,0)
                else:
                    net=architecture(name,w)
                    net.load_state_dict(torch.load(OUTPUT/"windows"/record/"training"/f"w{w}"/name/"0/best.pt",
                                                   weights_only=True)["model"])
                net.eval()
                cost=conv_profile(net,(2*w,*movie.shape[1:]),device="cuda")
                crop=tuple(n-2*margin for n in movie.shape[1:])
                gain=gain_map(crop,frozen["fits"][f"{base}:0"],head) if head else None
                core=Correction(net,gain,margin).eval() if head else net
                idx=np.array(offsets)+30
                host=(movie[idx].astype(np.float32)-mean)/std
                fp=torch.as_tensor(host,device="cuda")[None].contiguous(memory_format=torch.channels_last)
                fp32=core(fp).clone()
                net.half()
                example=fp.half()
                fp16_error=float((core(example).float()-fp32).square().mean().sqrt())
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                allocated=torch.cuda.memory_allocated()
                core(example)
                torch.cuda.synchronize()
                peak=(torch.cuda.max_memory_allocated()-allocated)/2**20
                graph=Graph(core,example)
                max_difference=float((graph(example).float()-core(example).float()).abs().max())
                jobs.append((base+("+"+head if head else ""),w,offsets,core,graph,example,cost,fp16_error,max_difference,peak))
    rows=[]
    for turn in range(5):
        for name,w,offsets,core,graph,x,cost,fp16,graph_error,peak in (jobs if turn%2==0 else reversed(jobs)):
            for engine,call in (("eager",core),("graph",graph)):
                elapsed=[]
                for _ in range(128):
                    start=time.perf_counter()
                    call(x)
                    torch.cuda.synchronize()
                    elapsed.append((time.perf_counter()-start)*1000)
                bench={}
                samples={}
                for mode in (("host","device") if turn%2==0 else ("device","host")):
                    bench[mode],samples[mode]=pipeline(call,source,offsets,mean,std,mode=="device")
                rows.append({"recording":record,"window":w,"method":name,"execution":engine,"round":turn+1,
                             "cost_conv_gflops":cost["conv_gflops"],"parameters":sum(p.numel() for p in core.parameters()),
                             "forward_p50_ms":np.median(elapsed),"forward_p95_ms":np.percentile(elapsed,95),
                             "host_ring_ms":bench["host"],"device_ring_ms":bench["device"],
                             "ring_max_difference_3_frames":np.max(np.abs(samples["host"]-samples["device"])),
                             "normalized_fp16_vs_fp32_rmse_first":fp16,"graph_max_difference":graph_error,
                             "eager_peak_extra_mib":peak,"fft_pairs":int("+" in name),"scores":128})
    write_csv(folder/"timing.csv",rows)
    print("timed",record,flush=True)


if __name__=="__main__":
    initialise()
    write_json(OUTPUT/"timing"/"protocol.json",{"hardware":hardware(),"batch":1,"network":"FP16, channels_last",
               "spectral":"reflected 16 pixels, FFT and gains FP32","rounds":5,"centres_per_round":128,
               "source":"frames 5650:5838, same 128 centres W2/W30","tiff":"warm OS file cache, decode through output D2H and scale",
               "wall_clock":"synchronised GPU forward, CPU wall time","device_ring":"one CPU-normalized new frame per input, gather on GPU",
               "unmeasured":"acquisition/write/display/disk cold start and graph capture"})
    for recording in RECORDS:
        run(recording)
