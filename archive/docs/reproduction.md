# Reproduction

The [result catalog](../results/README.md) contains the completed experimental endpoints. The public code includes TMASR-Net, reusable dataset/training/inference interfaces and the locked 252-run historical design study. Native external-method results are shared as scalar tables; their full training launchers and trained weights are not distributed here.

## Install and inspect

Follow the [installation instructions](../../README.md#installation-and-verification). [Python usage](../../docs/usage.md) shows TMASR-Net and the separate full-resolution controls. The synthetic example can list the reusable U-Net variants without training:

```sh
python examples/quickstart_synthetic.py --list-variants
```

For a small software demonstration, the same example accepts `--variant compact_di --device cpu --epochs 1 --output-dir outputs/quickstart`. It uses simulated data and demonstrates the generic full-resolution control, rather than reproducing TMASR-Net's reported results.

## Configure local recordings

Obtain the Neurofinder recordings from the [provider](https://github.com/codeneuro/neurofinder). Copy the public path template:

```sh
python -c "from shutil import copyfile; copyfile('configs/paths.example.json', 'configs/paths.local.json')"
```

Edit `recording_roots` for 01.00, 01.01 and 03.00. Each root points to the recording directory containing its TIFF frames. Relative values are resolved against the path-map file's directory. The template's `split_pattern` selects the supplied files in `configs/splits/neurofinder/`.

Historical configurations retain their original paths and experiment definitions. Always pass the local map with `--paths`; this replaces data locations without editing frozen configurations. Keep local paths, recordings, checkpoints and generated outputs out of Git.

```sh
dip-evidence data-check --paths configs/paths.local.json
```

This checks the recording roots, frame shapes, frozen splits and centre exclusion.

## Historical design-study workflow

The following commands produce task plans:

```sh
dip-evidence paper-core --paths configs/paths.local.json
dip-evidence paper-mechanism --paths configs/paths.local.json
```

The core contains 225 tasks and the mechanism study 27. Add `--execute` to train, or `--resume --execute` to resume saved checkpoints. Subsequent stages are:

```sh
dip-evidence paper-freeze --paths configs/paths.local.json --execute
dip-evidence paper-evaluate --paths configs/paths.local.json --scope all --execute
dip-evidence paper-latency --paths configs/paths.local.json --device cuda --execute
dip-evidence paper-report --paths configs/paths.local.json --execute
```

`scripts/run_paper_evidence_pipeline.py` combines this sequence and writes into the ignored `artifacts/` directory. It does not overwrite published `evidence/` tables. The configurations in `configs/exploratory/` support historical controls and remain referenced by the CLI and tests; they are not a schedule for new experiments.

## Inspect recorded evidence

- [Final scalar results](../results/results.csv): all experiment categories, with splits, seeds, units and measurement conditions.
- [Historical evidence](../../evidence/README.md): capacity and design-study source tables.
- [Native comparisons](external_comparison.md): method-specific information rules, validation coverage and conditional bootstrap.
- [Event ROC](event_roc_correction.md): corrected original-frame lookup.

The distribution manifest indexes only the two historical evidence collections. It is not a manifest for the whole repository or the newer final-result catalog. `scripts/build_distribution_manifest.py --check` is an optional integrity tool for that archived collection.

Real-recording scores use observed noisy frames. Previously inspected evaluation segments and fixed-model bootstrap are labelled accordingly; timing comparisons retain their device and execution scope.
