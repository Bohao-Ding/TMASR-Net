"""Official-network single-seed worker, bounded training and native evaluation."""
import argparse
import itertools
import importlib.util
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import yaml
from torch.nn import functional as F

from native_external_common import CONFIG, CONFIG_PATH, OUTPUT, PROJECT, UPSTREAM, admission_matches, check_upstream, deepcad_grid, load_movie, write_json


def advance_deepcad_sampler(worker, steps):
    # Replay only indices: no image reads, augmentation or optimizer updates.
    for _ in range(steps):
        try:
            next(worker.iterator._sampler_iter)
        except StopIteration:
            worker.iterator = iter(worker.loader)
            next(worker.iterator._sampler_iter)


def replay_fast_inputs(worker, steps):
    for epoch in range((steps-1)//worker.steps_per_epoch+1):
        worker.prepare_fast_epoch(epoch)
        updates = min(worker.steps_per_epoch, steps-epoch*worker.steps_per_epoch)
        # Projection_Loss draws 10 pairs of CPU crop coordinates per update.
        # Batched draws preserve RNG consumption; checkpoint equality is checked.
        torch.randint(0, worker.movie.shape[1]//2-19, (updates*20,))


def restore_native_worker(worker, checkpoint):
    steps = checkpoint['steps']
    if checkpoint['method'] != worker.method or not 0 < steps < worker.total_steps:
        raise ValueError('Checkpoint does not match an incomplete native training job')
    for key in ['numpy_rng', 'python_rng', 'torch_rng', 'cuda_rng']:
        if key not in checkpoint:
            raise ValueError('Resume requires the terminal checkpoint with complete RNG state')
    if worker.method == 'FAST':
        replay_fast_inputs(worker, steps)
        worker.sampler_seed = steps+1
        if random.getstate() != checkpoint['python_rng']:
            raise ValueError('FAST epoch augmentation replay differs from checkpoint')
    elif worker.method == 'DeepCAD-RT':
        advance_deepcad_sampler(worker, steps)
    else:
        raise ValueError('No interrupted CellMincer checkpoint requires resumption')
    if not torch.equal(torch.get_rng_state(), checkpoint['torch_rng']):
        raise ValueError('Replayed native sampling RNG differs from checkpoint')
    worker.model.load_state_dict(checkpoint['state_dict'])
    worker.optim.load_state_dict(checkpoint['optimizer'])
    np.random.set_state(checkpoint['numpy_rng'])
    random.setstate(checkpoint['python_rng'])
    torch.set_rng_state(checkpoint['torch_rng'])
    torch.cuda.set_rng_state(checkpoint['cuda_rng'])
    return steps


def native_checkpoint(worker, steps):
    return dict(state_dict=worker.model.state_dict(), optimizer=worker.optim.state_dict(),
                steps=steps, method=worker.method, metadata=worker.metadata,
                numpy_rng=np.random.get_state(), python_rng=random.getstate(),
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state())


def cell_configs(n_features):
    config = yaml.safe_load((UPSTREAM/'CellMincer'/CONFIG['CellMincer']['config']).read_text())
    from cellmincer.models import get_window_padding_from_config
    sizes = np.arange(32, 65, 2)
    pads = get_window_padding_from_config(config['model'], sizes)
    i = np.argmax(sizes/(sizes+2*pads))
    config['model']['n_global_features'] = n_features
    config['train'].update(x_window=int(sizes[i]), y_window=int(sizes[i]),
                           x_padding=int(pads[i]), y_padding=int(pads[i]),
                           n_iters=CONFIG['CellMincer']['iterations'])
    return config


class NativeWorker:
    def __init__(self, method, recording, profile=False, training_movie=None):
        self.method, self.recording = method, recording
        self.cfg = CONFIG[method]
        check_upstream(method)
        sys.path.insert(0, str(UPSTREAM/method))
        self.sampler_seed = 1
        self.current_epoch = -1
        self.movie = training_movie if training_movie is not None else (
            None if profile else load_movie(recording, 'train')
        )
        self.metadata = {}
        if method == 'FAST':
            from models.Unet_Lite import Unet_Lite
            from models.loss.loss import Projection_Loss
            spec = importlib.util.spec_from_file_location('fast_native_data_process', UPSTREAM/method/'datasets/data_process.py')
            data_process = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(data_process)
            self.model = Unet_Lite(4, 4, True, f_maps=[64, 64, 64], num_groups=32).cuda()
            self.projection = Projection_Loss()
            self.subimages, self.sampler = data_process.generate_subimages, data_process.sampler
            self.optim = torch.optim.Adam(self.model.parameters(), lr=self.cfg['lr'],
                                           weight_decay=self.cfg['weight_decay'], amsgrad=True)
            self.steps_per_epoch = 1 if profile else len(self.movie)-5
            self.total_steps = self.steps_per_epoch*self.cfg['epochs']
            if not profile:
                self.frame_means = np.asarray(self.movie.mean(axis=(1, 2), dtype=np.float64))
        elif method == 'DeepCAD-RT':
            sys.path.insert(0, str(UPSTREAM/method/'DeepCAD_RT_pytorch'))
            from deepcad.network import Network_3D_Unet
            self.model = Network_3D_Unet(f_maps=16).cuda()
            self.optim = torch.optim.Adam(self.model.parameters(), lr=self.cfg['lr'], betas=(.5, .999))
            if not profile:
                from deepcad.data_process import trainset
                movie = np.asarray(self.movie)-self.movie.mean(dtype=np.float32)
                p, gap = 150, int(150*.75)
                t, h, w = movie.shape
                gap_t, expected_patches = deepcad_grid(movie.shape)
                coordinates = {}
                for x, y, z in itertools.product(range((h-p+gap)//gap), range((w-p+gap)//gap),
                                                  range((t-2*p+gap_t)//gap_t)):
                    coordinates[str((x, y, z))] = dict(init_h=x*gap, end_h=x*gap+p,
                                                       init_w=y*gap, end_w=y*gap+p,
                                                       init_s=z*gap_t, end_s=z*gap_t+2*p)
                dataset = trainset(list(coordinates), coordinates, [movie], [0]*len(coordinates))
                self.loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=True,
                                                           num_workers=0, pin_memory=True)
                self.iterator = iter(self.loader)
                self.steps_per_epoch = len(self.loader)
                assert self.steps_per_epoch == expected_patches
                self.metadata.update(actual_patches_per_epoch=self.steps_per_epoch, native_gap_t=gap_t)
            else:
                self.steps_per_epoch = 1
            self.total_steps = self.steps_per_epoch*self.cfg['epochs']
        else:
            from cellmincer.models.spatial_unet_2d_temporal_denoiser import PlSpatialUnet2dTemporalDenoiser
            if profile:
                from cellmincer.util import OptopatchGlobalFeatureExtractor
                features = OptopatchGlobalFeatureExtractor(
                    np.random.default_rng(0).normal(size=(64, 32, 32)).astype('float32'),
                    np.ones(64, dtype=bool), max_depth=1).features
                n_features = len(features.feature_name_list)
                self.feature_names = features.feature_name_list
            else:
                from cellmincer.datasets import build_ws_denoising
                from cellmincer.datasets.datasets import MovieDataset, movie_collate_fn
                base = OUTPUT/f'cellmincer_preprocess/{recording}/train'
                import pickle
                with (base/'features.pkl').open('rb') as stream:
                    features = pickle.load(stream)
                n_features = len(features.feature_name_list)
            self.cell_config = cell_configs(n_features)
            self.model = PlSpatialUnet2dTemporalDenoiser(self.cell_config['model'], self.cell_config['train']).cuda()
            optimizers, schedulers = self.model.configure_optimizers()
            self.optim, self.scheduler = optimizers[0], schedulers[0]
            train = self.cell_config['train']
            if not profile:
                # The upstream optional memmap reader ignores the NPY header.
                # Its supported in-memory path preserves native data exactly.
                self.workspace = build_ws_denoising(str(base), self.cell_config['model'], use_memmap=False)
                dataset = MovieDataset([self.workspace], train['x_window'], train['y_window'],
                                       train['x_padding'], train['y_padding'], 13, 10)
                self.loader = torch.utils.data.DataLoader(dataset, batch_size=10,
                                                           collate_fn=movie_collate_fn, num_workers=0)
                self.iterator = iter(self.loader)
            self.steps_per_epoch = 1
            self.total_steps = self.cfg['iterations']
            self.metadata.update(cell_config=self.cell_config)
        if profile:
            if method == 'FAST':
                self.profile_input = torch.randn(1, 4, 512, 512, device='cuda')
            elif method == 'DeepCAD-RT':
                self.profile_input = torch.randn(1, 1, 150, 150, 150, device='cuda')
            else:
                train = self.cell_config['train']
                size = train['x_window']+2*train['x_padding']
                feats = torch.zeros(10, n_features, size, size, device='cuda')
                feats[:, self.feature_names.index('detrended_std_0')] = 1
                self.profile_batch = dict(padded_diff=torch.randn(10, 13, size, size, device='cuda'),
                                          features=feats, trend_mean_feature_index=self.feature_names.index('trend_mean_0'),
                                          detrended_std_feature_index=self.feature_names.index('detrended_std_0'),
                                          over_pivot=np.zeros(10, dtype=bool))

    def prepare_fast_epoch(self, epoch):
        self.current_epoch = epoch
        self.rotation, self.flip_x, self.flip_y = random.randrange(4), bool(torch.rand(1)>.5), bool(torch.rand(1)>.5)
        self.directions = np.array([random.random() < .5 for _ in range(len(self.movie)-1)])
        indices = np.arange(len(self.movie)-1)
        self.input_indices = indices+(~self.directions)
        self.target_indices = indices+self.directions
        self.input_mean = self.frame_means[self.input_indices].mean()
        self.target_mean = self.frame_means[self.target_indices].mean()

    def loss(self, step, profile=False):
        if self.method == 'FAST':
            if profile:
                x, y = self.profile_input, self.profile_input.roll(1, dims=1)
            else:
                epoch, start = divmod(step, self.steps_per_epoch)
                if epoch != self.current_epoch:
                    self.prepare_fast_epoch(epoch)
                x = torch.from_numpy(np.array(self.movie[self.input_indices[start:start+4]])).cuda()[None]-self.input_mean
                y = torch.from_numpy(np.array(self.movie[self.target_indices[start:start+4]])).cuda()[None]-self.target_mean
                x, y = torch.rot90(x, self.rotation, (2, 3)), torch.rot90(y, self.rotation, (2, 3))
                for axis, flip in [(2, self.flip_x), (3, self.flip_y)]:
                    if flip:
                        x, y = x.flip(axis), y.flip(axis)
            mask1, mask2 = self.sampler(x, self.sampler_seed)
            self.sampler_seed += 1
            small_x, small_y = self.subimages(x, mask1), self.subimages(y, mask2)
            with torch.no_grad():
                teacher = self.subimages(self.model(x), mask1)
            prediction = self.model(small_x)
            return F.mse_loss(prediction, small_y)+self.projection(prediction, small_y)+F.mse_loss(prediction, teacher)
        if self.method == 'DeepCAD-RT':
            if profile:
                x, y = self.profile_input, self.profile_input.roll(1, dims=2)
            else:
                try:
                    x, y = next(self.iterator)
                except StopIteration:
                    self.iterator = iter(self.loader)
                    x, y = next(self.iterator)
                x, y = x.cuda(non_blocking=True), y.cuda(non_blocking=True)
            prediction = self.model(x)
            return .5*F.l1_loss(prediction, y)+.5*F.mse_loss(prediction, y)
        if profile:
            batch = dict(self.profile_batch, padded_diff=self.profile_batch['padded_diff'].clone())
        else:
            try:
                batch = next(self.iterator)
            except StopIteration:
                self.iterator = iter(self.loader)
                batch = next(self.iterator)
            batch = {key: value.cuda(non_blocking=True) if torch.is_tensor(value) else value for key, value in batch.items()}
        occluded = self.model._occlude_data(batch)
        prediction = self.model(occluded['padded_diff'], batch['features'])
        return self.model._compute_noise2self_loss(prediction, occluded['middle_frames'],
                                                   occluded['occlusion_masks'], batch['over_pivot'])['rec_loss']

    def update(self, step, profile=False):
        self.optim.zero_grad(set_to_none=True)
        loss = self.loss(step, profile)
        loss.backward()
        self.optim.step()
        if self.method == 'CellMincer':
            self.scheduler.step()
        return loss.detach()


def train_or_profile(args):
    output = OUTPUT/(f'profiles/{args.profile_name}.json' if args.mode == 'profile'
                     else f'runs/{args.method}/{args.recording}/seed0/status.json')
    started = time.monotonic()
    previous_seconds = 0
    if args.resume:
        previous_seconds = json.loads(output.read_text())['seconds']
    status = dict(method=args.method, recording=args.recording, seed=0, state='initializing',
                  mode=args.mode, training_precision='fp32', config=CONFIG[args.method],
                  config_sha256=hashlib.sha256(CONFIG_PATH.read_bytes()).hexdigest(),
                  completion_first=args.completion_first, resumed=args.resume)
    write_json(output, status)
    try:
        synthetic = args.mode == 'profile' and not args.profile_real_data
        worker = NativeWorker(args.method, args.recording, profile=synthetic)
        status.update(parameters=sum(p.numel() for p in worker.model.parameters()), **worker.metadata)
        status.update(gpu=torch.cuda.get_device_name(0), torch_version=torch.__version__,
                      cuda_version=torch.version.cuda, cudnn_allow_tf32=torch.backends.cudnn.allow_tf32)
        worker.model.train()
        torch.cuda.reset_peak_memory_stats()
        if args.mode == 'profile':
            for i in range(2):
                worker.update(i, synthetic)
            torch.cuda.synchronize()
            if args.start_gate:
                write_json(OUTPUT/f'profiles/{args.profile_name}.ready', dict(ready=True))
                deadline = time.monotonic()+60
                while not Path(args.start_gate).exists():
                    if time.monotonic() > deadline:
                        raise TimeoutError('Parallel profile barrier timeout')
                    time.sleep(.05)
            measured = time.monotonic()
            for i in range(args.steps):
                loss = worker.update(i, synthetic)
            torch.cuda.synchronize()
            seconds = time.monotonic()-measured
            status.update(state='profile_complete', synthetic_cost_only=synthetic, real_input_cost_only=not synthetic, timed_steps=args.steps,
                          measured_seconds=seconds, updates_per_second=args.steps/seconds,
                          finite_loss=bool(torch.isfinite(loss).item()), peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        else:
            steps = 0
            if args.resume:
                checkpoint = torch.load(output.parent/'last.pt', map_location='cpu', weights_only=False)
                steps = restore_native_worker(worker, checkpoint)
                status.update(state='training', completed_steps=steps, required_steps=worker.total_steps,
                              resumed_from_steps=steps, sampling_replay_verified=True,
                              seconds=previous_seconds+time.monotonic()-started)
                write_json(output, status)
                print('RESUMED', args.method, args.recording, steps, 'sampling replay verified', flush=True)
            while steps < worker.total_steps and (args.max_seconds is None or time.monotonic()-started < args.max_seconds):
                loss = worker.update(steps)
                steps += 1
                if steps == 1:
                    torch.cuda.synchronize()
                    status.update(state='training', completed_steps=1, required_steps=worker.total_steps,
                                  peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                    write_json(output, status)
                if steps % 100 == 0:
                    value = float(loss.item())
                    if not np.isfinite(value):
                        raise ValueError('Nonfinite native training loss')
                    status.update(state='training', completed_steps=steps, required_steps=worker.total_steps,
                                  loss=value, seconds=previous_seconds+time.monotonic()-started)
                    write_json(output, status)
                    print(args.method, args.recording, steps, worker.total_steps, value, flush=True)
                if steps % 1000 == 0:
                    torch.save(native_checkpoint(worker, steps), output.parent/'last.pt')
            torch.cuda.synchronize()
            torch.save(native_checkpoint(worker, steps), output.parent/'last.pt')
            status.update(state='completed' if steps == worker.total_steps else 'budget_limited',
                          completed_steps=steps, required_steps=worker.total_steps, loss=float(loss.item()),
                          peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
        status['seconds'] = previous_seconds+time.monotonic()-started
        write_json(output, status)
    except Exception as error:
        status.update(state='failed', error=repr(error), seconds=previous_seconds+time.monotonic()-started)
        if torch.cuda.is_initialized():
            status['peak_reserved_mib'] = torch.cuda.max_memory_reserved()/2**20
        write_json(output, status)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', required=True, choices=CONFIG['methods'])
    parser.add_argument('--recording', default='01.00', choices=CONFIG['recordings'])
    parser.add_argument('--mode', choices=['profile', 'train'], required=True)
    parser.add_argument('--profile-name', default='profile')
    parser.add_argument('--steps', type=int, default=12)
    parser.add_argument('--profile-real-data', action='store_true')
    parser.add_argument('--start-gate')
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--completion-first', action='store_true')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.completion_first and (args.mode != 'train' or args.max_seconds is not None):
        parser.error('Completion-first applies only to admitted native-endpoint training')
    if args.resume and (args.mode != 'train' or not args.completion_first):
        parser.error('Resume requires the completion-first queue')
    if args.max_seconds is None and not args.completion_first:
        args.max_seconds = 120 if args.mode == 'profile' else CONFIG[args.method]['seconds_limit']
    if args.max_seconds is not None and (args.max_seconds > CONFIG[args.method]['seconds_limit'] or args.max_seconds <= 0):
        parser.error('Job budget exceeds frozen limit')
    if args.mode == 'train':
        admission = OUTPUT/f'runs/{args.method}/{args.recording}/seed0/admission.json'
        if not admission.exists():
            parser.error('Scientific training must be admitted by launch_native_external.py')
        lease = json.loads(admission.read_text())
        if bool(lease.get('completion_first', False)) != args.completion_first:
            parser.error('Queue completion policy differs from worker request')
        if not admission_matches(lease, args.max_seconds, {p.pid for p in psutil.Process().parents()}):
            parser.error('Invalid or stale queue admission')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)
    train_or_profile(args)
