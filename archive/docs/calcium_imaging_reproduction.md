# Reproducing the calcium-imaging results (archived r10)

For the current model use [two-map TMASR-Net](../../docs/jei/README.md). Table numbers and timing results below refer to the earlier uncompressed model.

See [protocols and parameters](calcium_protocol.md) for the split boundaries, scoring rules and table map. Start with one of the two routes below.

## A. Summarize saved records on CPU

If you have the companion Source_Data.zip, unpack it outside this checkout. From the repository root, point the summarizer at the extracted evidence directory. Use a working copy, since the command rewrites the five derived CSVs under jei_native/.

```bash
python -m pip install numpy pandas
python scripts/summarize_jei_revision.py --evidence /path/to/Research/artifacts/spectral_evidence_20261127
```

This reads event tables in native/ and native_notebook/, per-recording timing and quality records in jei_native/, and summary/{native,folded_timing}.csv. It checks event identities and reference amplitudes before calculating amplitude errors. The outputs are amplitude.csv, amplitude_quartiles.csv, timing_rounds.csv, timing_summary.csv and quality_check.csv. The console also reports the effect of folding. This route checks recorded measurements without rerunning inference.

## B. Rebuild from provider recordings

Run commands from the repository root using a CUDA-enabled PyTorch installation. Install the package and the dependencies used by the experiment scripts.

```bash
python -m pip install -e ".[calcium]"
```

The scripts stage third-party inputs under `paper_data/` and write models, scores and logs under `artifacts/`. Both directories are ignored by Git. Use a fresh working directory for a fresh run. In particular, the native comparison reuses a recording's existing score file or training checkpoint when present.

### Paired optical recordings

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

Run the matched spatial grids before the additional mean comparison. The latter reuses the trained 60-neighbour weights. The six-neighbour controls have their own fits.

```bash
python scripts/prepare_spectral_evidence.py windows
python scripts/run_spectral_windows.py
python scripts/prepare_spectral_evidence.py long_control
python scripts/run_long_window_controls.py
python scripts/summarize_spectral_evidence.py windows long_control
python scripts/prepare_spectral_evidence.py causal_optical
python scripts/run_causal_reference.py optical
python scripts/summarize_causal_reference.py optical
python scripts/run_causal_reference.py simulation
python scripts/summarize_causal_reference.py simulation
```

### Native baselines

Clone [DeepCAD-RT](https://github.com/cabooster/DeepCAD-RT) into `.external_methods/DeepCAD-RT`. For the general native comparison, also clone [FAST](https://github.com/FDU-donglab/FAST) into `.external_methods/FAST` and generate the window-length checkpoints described above. Use each upstream checkout and its dependencies at the revision recorded in [`configs/external_comparison_v1.json`](../../configs/external_comparison_v1.json).

Run both commands. The first prepares the FAST and common-frame results, including earlier short-budget controls. The second produces the five-epoch terminal checkpoint reported in Table 2. The native comparison uses the low-signal training prefix and scores 650 common centres per recording.

```bash
python scripts/run_spectral_native.py
python scripts/run_spectral_native.py --notebook
python scripts/summarize_spectral_evidence.py native
```

### Runtime

Keep the trained weights fixed. The last command summarizes the local outputs using the same calculations as route A.

```bash
python scripts/benchmark_folded_subpixel.py
python scripts/summarize_spectral_evidence.py folded
python scripts/benchmark_jei_native.py
python scripts/summarize_jei_revision.py
```

### Spike-timed recordings and causal windows

The three manifests in [`configs/calcium_imaging/`](../../configs/calcium_imaging/) identify disjoint groups of nine development animals, six confirmation animals and six later audit animals from [DANDI 000168](https://dandiarchive.org/dandiset/000168). The manifests contain asset references and file sizes. The two freeze files specify the methods, endpoints and exact ordering of the independent cohorts. Each animal's early unlabeled segment can be used for within-recording fitting. The later scoring segment and spike labels are held out from that fitting.

```bash
python scripts/prepare_spectral_evidence.py dandi
python scripts/run_causal_ephys.py development
python scripts/prepare_spectral_evidence.py dandi_transfer
python scripts/run_causal_ephys.py confirmation
python scripts/prepare_spectral_evidence.py dandi_audit
python scripts/run_causal_ephys.py audit
python scripts/benchmark_causal_ephys.py audit
python scripts/summarize_causal_ephys.py audit
python scripts/summarize_dense_ephys.py
python scripts/audit_causal_partitions.py
```

The partition audit also requires the optical and simulated control records from route B. The causal comparison matches the trained symmetric and past-only windows in input count and maximum absolute lag. It reports pre-spike baseline, post-spike response, quiet-period variability, and the response to replacing future frames. Acquisition wait and inference latency are measured separately. The `confirmation_extra` mode uses additional sweeps of the same confirmation animals and needs the primary confirmation outputs.

## Optional earlier cross-film experiments

The earlier cross-film checks use grayscale frames with synthetic noise. Input filenames for Sintel, Tears of Steel and Big Buck Bunny are specified in `scripts/run_cuda_supplement_video.py` and are read from `paper_data/cuda_supplement_20261127/`. The later spectral transfer script also expects `paper_data/spectral_evidence_20261127/Spring.webm`. Obtain the films from Blender Studio or the original project pages and observe the terms of each source.
