"""Fit W_o scales to train activation covariance, retaining the existing layer scale dictionary."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weighted_loss(weight, code, scale, covariance):
    error = code * scale[:, None] - weight
    return float(np.sum((error @ covariance) * error))


def main():
    shard, covariance_dir, prior, output = map(Path, sys.argv[1:])
    output.mkdir()
    fit = np.load(covariance_dir / "fit.npy", mmap_mode="r")
    holdout = np.load(covariance_dir / "heldout.npy", mmap_mode="r")
    assert fit.shape == holdout.shape == (24,48,64,64)
    with shard.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    prior_layers = json.loads((prior / "layers.json").read_bytes())
    results = []
    for layer in range(24):
        info = header[f"model.llm.layers.{layer}.attn.wo_ud.weight"]
        assert info["dtype"] == "BF16" and info["shape"] == [2304,3072]
        bf = np.memmap(shard, mode="r", dtype="<u2", offset=8+length+info["data_offsets"][0], shape=(2304,48,64))
        source = (bf.astype("<u4") << 16).view("<f4")
        previous_codes, previous_scales = prior/f"{layer}-fit.i8", prior/f"{layer}-scales.f32"
        assert digest(previous_codes) == prior_layers[layer]["fitted_codes"]
        assert digest(previous_scales) == prior_layers[layer]["scales"]
        codes = np.fromfile(previous_codes, dtype="i1").reshape(2304,48,64)
        scales = np.fromfile(previous_scales, dtype="<f4").reshape(2304,48)
        palette = np.unique(scales).astype("f8")
        assert np.isfinite(palette).all() and palette.min() >= 0
        new_codes, new_scales = codes.copy(), scales.copy()
        losses = np.zeros((2,2))
        for block in range(48):
            weight = np.ascontiguousarray(source[:,block], dtype="f8")
            start = codes[:,block].astype("f8")
            old_scale = scales[:,block].astype("f8")
            h = fit[layer,block].copy()
            h.flat[::65] += max(1e-14,0.05*np.trace(h)/64)
            projected = start @ h
            denom = np.sum(projected*start, axis=1)
            optimum = np.divide(np.sum(projected*weight,axis=1),denom,out=old_scale.copy(),where=denom>0)
            hi = np.searchsorted(palette,optimum).clip(0,len(palette)-1)
            lo = (hi-1).clip(0)
            best = old_scale.copy()
            for index in (lo,hi):
                trial = palette[index]
                best = np.where(abs(trial-optimum)<abs(best-optimum),trial,best)
            quant = start.copy()
            error = quant - np.divide(weight,best[:,None],out=np.zeros_like(weight),where=best[:,None]!=0)
            delta = error @ h
            for order in (range(64),reversed(range(64))):
                for col in order:
                    old = quant[:,col]
                    new = np.clip(np.rint(old-delta[:,col]/h[col,col]),-127,127)
                    delta += (new-old)[:,None]*h[col]
                    quant[:,col] = new
            new_codes[:,block] = quant.astype("i1")
            new_scales[:,block] = best.astype("f4")
            for arm,(q,sc) in enumerate(((start,old_scale),(quant,best))):
                for split,cov in enumerate((fit,holdout)):
                    losses[arm,split] += weighted_loss(weight,q,sc,cov[layer,block])
        trial_codes, trial_scales = output/f"{layer}-fit.i8", output/f"{layer}-scales.f32"
        new_codes.tofile(trial_codes)
        new_scales.tofile(trial_scales)
        assert np.isfinite(losses).all() and np.isin(new_scales,palette).all()
        results.append(dict(layer=layer,changed=int(np.count_nonzero(codes!=new_codes)),
                            changed_scales=int(np.count_nonzero(scales!=new_scales)),palette_size=len(palette),
                            fit_parent=losses[0,0],fit_trial=losses[1,0],holdout_parent=losses[0,1],
                            holdout_trial=losses[1,1],parent_codes=digest(previous_codes),
                            parent_scales=digest(previous_scales),fitted_codes=digest(trial_codes),scales=digest(trial_scales)))
        (output/"layers.json").write_text(json.dumps(results,indent=2)+"\n")
        print(layer, results[-1]["changed_scales"],losses[1,1]/losses[0,1], flush=True)


if __name__=="__main__":
    main()
