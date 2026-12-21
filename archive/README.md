# Historical experiments

For the two-projection model with a bounded 12-frame correction, use the [current TMASR-Net guide](../docs/jei/README.md). The studies below used earlier configurations. Their timing measurements and figure numbers apply to those configurations.

| Study | Documentation |
|---|---|
| Backbone design and training objectives | [Technical report](docs/technical_report.md) · [中文报告](docs/technical_report.zh-CN.md) · [Reproduction](docs/reproduction.md) |
| Calcium imaging with the uncompressed model | [Protocol](docs/calcium_protocol.md) · [Reproduction](docs/calcium_imaging_reproduction.md) |
| Baseline comparisons | [External methods](docs/external_comparison.md) · [Diagnostics](docs/historical_native_diagnostics.md) |
| Event detection | [Corrected frame indexing and ROC analysis](docs/event_roc_correction.md) |

## Data and figures

The [results catalogue](results/README.md) links 136 [experiment definitions](results/experiments.csv) to 17,117 [scalar results](results/results.csv) through `experiment_id`. The [architecture comparison](results/figure/architecture_comparison.png) illustrates the earlier backbone.

Run all commands from the repository root. The [evidence tables](../evidence/README.md), [configuration files](../configs/) and [scripts](../scripts/) remain at their original paths for reproducibility.
