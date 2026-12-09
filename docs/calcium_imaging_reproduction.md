# Calcium imaging experiments

Run commands from the repository root using a CUDA-enabled PyTorch installation. Install the package and the dependencies used by the experiment scripts.

```bash
python -m pip install -e ".[calcium]"
```

The scripts stage third-party inputs under `paper_data/` and write models, scores and logs under `artifacts/`. Both directories are ignored by Git. Use a fresh working directory for a fresh run. In particular, the native comparison reuses a recording's existing score file or training checkpoint when present.

## Paired optical recordings

The inputs are paired low- and high-SNR recordings from DeepCAD-RT. Obtain them under the terms in the provider records for [mouse](https://zenodo.org/records/6321543), [zebrafish](https://zenodo.org/records/6339707) and [fly](https://zenodo.org/records/6296555).

```bash
python scripts/prepare_spectral_evidence.py prefix
python scripts/run_cuda_supplement_paired.py zebrafish_01 --train
python scripts/run_cuda_supplement_paired.py mouse_04 --train
python scripts/run_cuda_supplement_paired.py mouse_05 --train
python scripts/run_transient_improvement.py dev
python scripts/run_transient_improvement.py fly
python scripts/run_spectral_paired.py fit
python scripts/prepare_spectral_evidence.py paired
python scripts/run_spectral_paired.py test
```

The initial training uses the first 900 frames. Checkpoint selection uses frames 900–1199. Spectral calibration uses frames 1200–1499. The later optical confirmation uses source frames 4800–5599 before trimming boundaries. Keep the fitted settings fixed when scoring this interval.

To compare the two symmetric input lengths on the same centres, stage `windows` and run `python scripts/run_spectral_windows.py`. For the separate causal comparison, stage `causal_optical` and run `python scripts/run_causal_reference.py optical`. Its `simulation` mode uses independent synthetic realizations and can run without optical recordings.

## Native baselines

Clone [DeepCAD-RT](https://github.com/cabooster/DeepCAD-RT) into `.external_methods/DeepCAD-RT`. For the general native comparison, also clone [FAST](https://github.com/FDU-donglab/FAST) into `.external_methods/FAST` and generate the window-length checkpoints described above. Use each upstream checkout and its dependencies at the revision recorded in [`configs/external_comparison_v1.json`](../configs/external_comparison_v1.json).

After preparing the paired optical inputs and calibrations, run `python scripts/run_spectral_native.py --notebook` for the five-epoch DeepCAD-RT comparison. This branch uses DeepCAD-RT's odd/even patch training on the first 900 frames and scores 650 common test centres per recording. It writes image PSNR and signed fixed-time relative amplitude errors. It evaluates four recordings, including `zebrafish_01`, which already had a five-epoch run in the original study. The command without `--notebook` runs the separate native comparison, with output under its own directory.

## Runtime

With both native comparisons and the window-length checkpoints available, run `python scripts/benchmark_jei_native.py`. Install the upstream model dependencies in the active environment. The script takes 800 decoded frames per recording and times the return of the common 650 outputs. It runs one warm-up and three timed rounds with FP32 eager execution and cuDNN TF32. It writes wall time and CUDA forward time to `artifacts/spectral_evidence_20261127/jei_native/`.

For matched Graph and eager timings, run `python scripts/benchmark_folded_subpixel.py` after the window-length runs. The warm TIFF benchmark includes file reads, normalization, inference and return to host memory. At 30 Hz, the symmetric 60-neighbour window adds one second of acquisition look-ahead separately from processing time.

## Spike-timed recordings and causal windows

The three manifests in [`configs/calcium_imaging/`](../configs/calcium_imaging/) identify disjoint groups of nine development animals, six confirmation animals and six later audit animals from [DANDI 000168](https://dandiarchive.org/dandiset/000168). The manifests contain asset references and file sizes. The two freeze files specify the methods, endpoints and exact ordering of the independent cohorts. Each animal's early unlabeled segment can be used for within-recording fitting. The later scoring segment and spike labels are held out from that fitting.

```bash
python scripts/prepare_spectral_evidence.py dandi
python scripts/run_causal_ephys.py development
python scripts/prepare_spectral_evidence.py dandi_transfer
python scripts/run_causal_ephys.py confirmation
python scripts/prepare_spectral_evidence.py dandi_audit
python scripts/run_causal_ephys.py audit
```

The causal comparison matches the trained symmetric and past-only windows in input count and maximum absolute lag. It reports pre-spike baseline, post-spike response, quiet-period variability, and the response to replacing future frames. Acquisition wait and inference latency are measured separately. The `confirmation_extra` mode uses additional sweeps of the same confirmation animals and needs the primary confirmation outputs.

## Cross-film checks

The supplementary cross-film checks use grayscale frames with synthetic noise. Input filenames for Sintel, Tears of Steel and Big Buck Bunny are specified in `scripts/run_cuda_supplement_video.py` and are read from `paper_data/cuda_supplement_20261127/`. The later spectral transfer script also expects `paper_data/spectral_evidence_20261127/Spring.webm`. Obtain the films from Blender Studio or the original project pages and observe the terms of each source.
