"""Run the authors' five-epoch notebook patch schedule on a 900-frame training prefix."""
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from cuda_supplement_common import ROOT, atomic_checkpoint, hardware, seed_run, write_csv, write_json


def notebook_fit(record, early, out):
    sys.path.insert(0, str(ROOT / ".external_methods/DeepCAD-RT/DeepCAD_RT_pytorch"))
    sys.path.append(str(ROOT / ".external_methods/.venv/Lib/site-packages"))
    from deepcad.data_process import get_gap_t, trainset
    from deepcad.network import Network_3D_Unet

    seed_run(0)
    model = Network_3D_Unet(f_maps=16).cuda().to(memory_format=torch.channels_last_3d)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"training.json").exists():
        model.load_state_dict(torch.load(out/"final.pt",weights_only=True)["model"])
        return model.eval()
    train = early[:900].astype(np.float32)
    mean = float(train.mean(dtype=np.float64))
    train -= mean
    size, gap = 150, 90
    args = SimpleNamespace(patch_t=size,patch_x=size,patch_y=size,gap_x=gap,gap_y=gap,train_datasets_size=3000)
    step = get_gap_t(args, train, 1)
    coords = [{"init_h":y,"end_h":y+size,"init_w":x,"end_w":x+size,"init_s":t,"end_s":t+2*size}
              for y in range(0,train.shape[1]-size+1,gap)
              for x in range(0,train.shape[2]-size+1,gap)
              for t in range(0,len(train)-2*size+1,step)]
    patches = trainset(list(range(len(coords))),dict(enumerate(coords)),[train],[0]*len(coords))
    optimizer = torch.optim.Adam(model.parameters(),lr=5e-5,betas=(.5,.999))
    scaler = torch.amp.GradScaler("cuda")
    logs = []
    start = time.perf_counter()
    for epoch in range(1,6):
        losses = []
        model.train()
        for count, index in enumerate(torch.randperm(len(patches)).tolist(),1):
            x, target = patches[index]
            x, target = x[None].cuda(), target[None].cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.float16):
                estimate = model(x).float()
            loss = .5*(F.l1_loss(estimate,target)+F.mse_loss(estimate,target))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))
            if count%1000==0:
                print(record,epoch,count,"elapsed",round(time.perf_counter()-start),flush=True)
        logs.append({"epoch":epoch,"patches":len(patches),"training_loss":float(np.mean(losses)),
                     "elapsed_seconds":time.perf_counter()-start})
        write_csv(out/"epochs.csv",logs)
        print(record,"epoch",epoch,"complete",len(patches),flush=True)
    atomic_checkpoint(out/"final.pt",{"model":model.state_dict()})
    write_json(out/"training.json",{"hardware":hardware(),"patch_shape":[size]*3,"spatial_gap":gap,"temporal_gap":step,
               "patches_per_epoch":len(patches),"epochs":5,"steps":len(patches)*5,"scale_factor":1,
               "seed":0,"training_prefix":[0,900],"training_mean":mean,"terminal_checkpoint":True,
               "training_precision":"FP16 autocast with dynamic loss scaling and FP32 reduction",
               "seconds":time.perf_counter()-start,
               "schedule":"https://github.com/cabooster/DeepCAD-RT/blob/main/DeepCAD_RT_pytorch/notebooks/demo_train_pipeline.ipynb"})
    return model.eval()
