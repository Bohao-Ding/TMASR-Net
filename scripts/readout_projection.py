"""Minimum squared image change that preserves predeclared linear measurements."""
import numpy as np
import torch


class ReadoutProjection:
    def __init__(self, readouts):
        a=np.asarray(readouts,dtype=np.float64)
        pixels=np.flatnonzero(np.any(a!=0,axis=0))
        self.pixels=torch.as_tensor(pixels,device="cuda")
        rows=torch.as_tensor(np.ascontiguousarray(a[:,pixels]),device="cuda")
        self.rows=rows.float()
        self.lift=torch.linalg.pinv(rows).T.float().contiguous()

    def __call__(self,raw,base):
        out=base.float().contiguous().clone()
        flat=out.flatten(1)
        observed=raw.float().reshape(len(raw),-1)[:,self.pixels]
        source=flat[:,self.pixels]
        delta=(observed-source) @ self.rows.T
        flat[:,self.pixels]=source+delta @ self.lift
        return out

    def rebuild(self,raw,base):
        output=np.empty_like(base,dtype=np.float32)
        for i in range(0,len(base),32):
            obs=torch.as_tensor(np.ascontiguousarray(raw[i:i+32]),device="cuda")
            src=torch.as_tensor(np.ascontiguousarray(base[i:i+32]),device="cuda")
            output[i:i+32]=self(obs,src).cpu().numpy()
        return output


def disk_matrix(shape,points):
    y,x=np.mgrid[-4:5,-4:5]
    selected=x*x+y*y<=16
    rows=np.zeros((len(points),*shape),dtype=np.float32)
    for i,(cy,cx) in enumerate(points):
        rows[i,cy+y[selected],cx+x[selected]]=1/selected.sum()
    return rows.reshape(len(rows),-1)
