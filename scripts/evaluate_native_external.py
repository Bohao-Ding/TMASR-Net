"""Evaluate a completed native checkpoint on shared, original-index endpoints."""
import argparse
import csv
import itertools
import json
import sys
import time

import numpy as np
import torch

from native_external_common import CONFIG, OUTPUT, PROJECT, common_centres, load_movie, write_json
from run_native_external import NativeWorker


def tile_axis(length, patch=150, gap=112):
    starts = [min(i*gap, length-patch) for i in range(int(np.ceil((length-patch+gap)/gap)))]
    for i, start in enumerate(starts):
        left = 0 if i == 0 else (patch-gap)//2
        right = patch if i == len(starts)-1 else patch-(patch-gap)//2
        yield start, left, right


def native_intensity_factor(raw_sum, output_sum):
    ratio = float(raw_sum/output_sum)
    if ratio < 0 or not np.isfinite(ratio):
        raise ValueError('Invalid native DeepCAD-RT patch intensity ratio')
    return np.sqrt(ratio)


def native_prediction(worker, movie, recording, split, fast_mean=None):
    model = worker.model.eval()
    if worker.method == 'FAST':
        mean = float(movie.mean(dtype=np.float32)) if fast_mean is None else fast_mean
        prediction = np.zeros(movie.shape, dtype='float32')
        with torch.inference_mode():
            for start in range(len(movie)-3):
                x = torch.from_numpy(np.array(movie[start:start+4]))[None].cuda()-mean
                output = model(x)[0].cpu().numpy()
                if start == 0:
                    prediction[:4] = output
                else:
                    prediction[start:start+3] = .5*(prediction[start:start+3]+output[:3])
                    prediction[start+3] = output[3]
        return prediction+mean
    if worker.method == 'DeepCAD-RT':
        mean = float(movie.mean(dtype=np.float32))
        prediction = np.empty(movie.shape, dtype='float32')
        covered = np.zeros(movie.shape, dtype=bool)
        axes = [list(tile_axis(length)) for length in movie.shape]
        with torch.inference_mode():
            for temporal, horizontal, vertical in itertools.product(*axes):
                starts = [axis[0] for axis in (temporal, horizontal, vertical)]
                raw = np.array(movie[tuple(slice(start, start+150) for start in starts)])
                x = torch.from_numpy(raw-mean)[None, None].cuda()
                output = model(x)[0, 0].cpu().numpy()+mean
                crop = tuple(slice(axis[1], axis[2]) for axis in (temporal, horizontal, vertical))
                target = tuple(slice(axis[0]+axis[1], axis[0]+axis[2]) for axis in (temporal, horizontal, vertical))
                # Preserve the published postprocessor's noisy-patch intensity correction.
                factor = native_intensity_factor(raw[crop].sum(dtype=np.float32), output[crop].sum(dtype=np.float32))
                prediction[target] = output[crop]*factor
                covered[target] = True
        assert covered.all()
        return prediction
    from cellmincer.datasets import build_ws_denoising
    cfg = dict(worker.cell_config['model'], occlude_padding=False)
    workspace = build_ws_denoising(str(OUTPUT/f'cellmincer_preprocess/{recording}/{split}'),
                                   cfg, use_memmap=False, device=torch.device('cuda'))
    prediction = model.denoising_model.denoise_movie(workspace).numpy()
    return prediction*workspace.cached_features.norm_scale+workspace.bg_movie_txy


def evaluate(method, recording):
    directory = OUTPUT/f'runs/{method}/{recording}/seed0'
    if method == 'TMASR-Net':
        from types import SimpleNamespace
        sys.path.insert(0, str(PROJECT/'src'))
        from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant
        source = PROJECT/f'artifacts/paper_evidence_v1/core/{recording}/w2/paper_subpixel_b8d3_mse/seed0/best.pt'
        checkpoint = torch.load(source, map_location='cpu', weights_only=False)
        model = create_variant('paper_subpixel_b8d3_mse', input_channels=4).cuda().eval()
        model.load_state_dict(checkpoint['model_state'], strict=True)
        worker = SimpleNamespace(model=model, method=method)
        status = dict(parameters=sum(p.numel() for p in model.parameters()), source_checkpoint=str(source))
        directory.mkdir(parents=True, exist_ok=True)
    else:
        status = json.loads((directory/'status.json').read_text())
        if status['state'] != 'completed':
            raise ValueError('Only native terminal checkpoints enter final comparison')
        checkpoint = torch.load(directory/'last.pt', map_location='cpu', weights_only=False)
        assert checkpoint['steps'] == status['required_steps']
        worker = NativeWorker(method, recording, profile=True)
        worker.model.load_state_dict(checkpoint['state_dict'], strict=True)
    metadata = json.loads((OUTPUT/f'cache/{recording}/metadata.json').read_text())
    sys.path.insert(0, str(PROJECT/'src'))
    from deepinterpolation_improve.experiments.paper_evidence_v1.metrics import frame_metrics
    from deepinterpolation_improve.experiments.blind_temporal.simulation import local_ssim
    mean, std = metadata['normalisation']['mean'], metadata['normalisation']['std']
    summary = {}
    for split in ['val', 'test']:
        movie = load_movie(recording, split)
        started = time.monotonic()
        if method == 'TMASR-Net':
            prediction = np.zeros(movie.shape, dtype='float32')
            with torch.inference_mode():
                for i in common_centres(len(movie)):
                    x = torch.from_numpy(np.array(movie[i+np.array([-2, -1, 1, 2])]))[None].cuda()
                    prediction[i] = worker.model((x-mean)/std)[0, 0].cpu().numpy()*std+mean
        else:
            prediction = native_prediction(worker, movie, recording, split)
        torch.cuda.synchronize()
        native_seconds = time.monotonic()-started
        if prediction.shape != movie.shape or not np.isfinite(prediction).all():
            raise ValueError('Invalid native prediction shape or values')
        np.save(directory/f'{split}_prediction.npy', prediction)
        rows = []
        offset = metadata['raw_splits'][split][0]
        for i in common_centres(len(movie)):
            target = np.asarray(movie[i])
            reconstructed = prediction[i]
            values = frame_metrics(torch.from_numpy((reconstructed-mean)/std)[None, None],
                                   torch.from_numpy((target-mean)/std)[None, None])
            rows.append(dict(frame_index=int(offset+i),
                             **{name: float(value[0]) for name, value in values.items()},
                             standard_local_ssim=local_ssim(np.clip(reconstructed/65535., 0, 1)[None],
                                                            np.clip(target/65535., 0, 1)[None])))
        with (directory/f'{split}_metrics.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        preprocessing = OUTPUT/f'cellmincer_preprocess/{recording}/{split}/preprocess_receipt.json'
        preprocessing_seconds = json.loads(preprocessing.read_text())['seconds'] if method == 'CellMincer' else 0.
        summary[split] = dict(frame_count=len(rows), original_first_frame=rows[0]['frame_index'],
                             original_last_frame=rows[-1]['frame_index'],
                             means={name: float(np.mean([r[name] for r in rows])) for name in rows[0] if name != 'frame_index'},
                             native_prediction_seconds=native_seconds, preprocessing_seconds=preprocessing_seconds,
                             timing_scope='native inference including transfers, stitching and CPU output; not balanced benchmark',
                             information_condition=('whole-centre-frame excluded, w2' if method == 'TMASR-Net'
                                                    else 'native current-frame access; CellMincer block-level transductive statistics'),
                             endpoint='observed-frame reconstruction diagnostic',
                             ssim_definition='existing 11x11 Gaussian sigma1.5, population covariance, valid interior, raw/65535 clipped, range1',
                             previously_inspected=split == 'test')
        del movie, prediction
    write_json(directory/'evaluation.json', dict(method=method, recording=recording, seed=0,
                                                checkpoint_steps=checkpoint.get('steps'), parameters=status['parameters'],
                                                source_checkpoint=status.get('source_checkpoint'),
                                                comparison_quality_ranking_valid=False, splits=summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=CONFIG['methods']+['TMASR-Net'])
    parser.add_argument('--recording', required=True, choices=CONFIG['recordings'])
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    evaluate(args.method, args.recording)
