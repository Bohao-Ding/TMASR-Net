# Historical native-comparison diagnostics

This appendix preserves the validation coverage and preprocessing record behind the immutable scalar catalog. Current performance comparisons use the twelve common evaluation blocks in the [native comparison report](external_comparison.md).

## Validation coverage and fixed-weight sensitivity

The scalar catalog retains all 24 native method–record–block results. CellMincer/01.00 validation is explicitly flagged `NUMERICALLY_UNSTABLE_NATIVE_OUTPUT`: PSNR −97.7918 dB. It is excluded from stable validation aggregation, and there is **no stable complete three-record CellMincer validation mean**. The other 23 blocks remain normal native endpoints.

The fixed-weight diagnosis identified amplified correlation features at 512 constant-zero pixels. A guard zeroed 34 correlation channels only at those pixels and obtained **21.1524 dB** on the same 187 validation centres. This is published as a distinct post-hoc sensitivity experiment, not a replacement for the native result or evidence that training was repaired. The saved native evaluation result remains 21.0824 dB. Constant-zero pixels in training/evaluation were not audited by this diagnosis.

CellMincer/01.01's earlier preprocessing adaptation is separate: a positive empirical variance floor and an affine-equivalent polynomial time basis made the native preprocessing executable while retaining the network, loss, sampling and training endpoint.

## Historical validation bootstrap

The common validation subset 01.01/03.00 is explicitly post hoc and uses the same two records for every method. Its CellMincer difference is 1.3345 dB, interval [−0.7848, 3.4493] dB. This does not restore the three-record validation estimand or imply statistical equivalence or clean-denoising superiority.

Validation differences at block length 150 frames: FAST 0.5414 dB [0.4097, 0.7339]; DeepCAD-RT 0.1065 dB [0.0382, 0.1603]. The scalar catalog preserves all recorded block lengths and local-SSIM endpoints.
