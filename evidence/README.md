# Historical experimental evidence

Source tables and measurements for two completed studies:

- `capacity_study_v1/`: 405 trained runs across three recordings, three windows, nine models and five seeds, plus 135 separately labelled deterministic temporal-mean evaluations.
- `paper_evidence_v1/`: 225 core and 27 mechanism runs, paired effects, temporal means and device-specific latency records. The `Figure6_...` files are the historical computation-placement plot, rather than a figure-number reference to the current manuscript.
- `distribution_manifest.json`: source, size, integrity and redaction metadata for these two collections. Execution-progress summaries are not distributed.

The original private path mapping is replaced by the repository-relative `paper_evidence_v1/tables/source_mapping.public.csv`. These files contain derived metrics, metadata and rendered plots, without model weights or recoverable image arrays.

See [data provenance and licensing](../docs/data_and_licensing.md) for reuse conditions and the [TMASR-Net guide](../docs/jei/README.md) for the current evaluation protocol.
