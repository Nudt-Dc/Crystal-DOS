# Reproducing the JCTC analyses

*Density-of-States Supervision for Predicting Bulk and Shear Moduli from Crystal Structure Alone*

Use the matching **jctc_20261215** directory in [Crystal-DOS-ResearchData](https://github.com/Nudt-Dc/Crystal-DOS-ResearchData). Keep the data repository's root CSVs. The commands below assume the two repository roots are siblings. Run them from their parent directory. Use a fresh output folder outside either repository. No API credentials, network requests, checkpoints or GPU are needed for these calculations.

## 1. Recompute the reported statistics

Tested on Python 3.12.14. Install the analysis dependencies separately from the original training environment.

~~~sh
python -m pip install -r Crystal-DOS/jctc_20261215/requirements-analysis.txt
python Crystal-DOS/jctc_20261215/reproduce.py --data Crystal-DOS-ResearchData --out reproduced
python Crystal-DOS/jctc_20261215/probe_math.py
~~~

Use standard Python with assertions enabled. Preserve the original file bytes when downloading. The checksum lists cover the source and data inputs relative to each repository root. A successful run writes verification.json and numerical tables. The synthetic test checks spectral integration and ridge selection against direct linear solves.

| Output | Reconstruction |
|---|---|
| validation, paired_deltas | Mean absolute error (MAE) for each run from absolute errors, sample SD across runs, matched differences and first minimum of each validation score trajectory |
| group_metrics | Equal-material analysis with 2,000 paired material resamples per group, including median differences and fold directions |
| probe_metrics, scores, probe_contrasts | Held-out MP descriptor scores, including pooled RMSE and R² from second moments, and nine matched comparisons |
| potnet | 48 validation cells from 648 matched units |
| external_summary, external_primary | Run-level MAE means and sample SDs for all 72 external groups, 12 primary differences and archived CI endpoints |
| verification.json | Counts, software versions and timing summaries from saved measurements |

## 2. Rebuild the six quantitative figures

Use NumPy and Matplotlib. Rendering was checked separately with NumPy 2.5.0 and Matplotlib 3.11.0. Arial is preferred. Font substitution can change the PDF layout slightly.

~~~sh
python Crystal-DOS/jctc_20261215/plots.py --data Crystal-DOS-ResearchData --out figures
python Crystal-DOS/jctc_20261215/pairing.py --data Crystal-DOS-ResearchData --out figures
python Crystal-DOS/jctc_20261215/potnet.py --data Crystal-DOS-ResearchData --out figures
~~~

The first script produces Figures 3, 5, 6 and S2 with a numerical ledger. The other scripts produce Figures 4 and S1 respectively. All six use the original figure inputs. The conceptual illustrations and TOC are separate artwork.

## 3. Trace an experiment

Join validation_runs.csv to configs.json by config_id. The 54 exact configuration records each apply to nine partitions. Use resource, fold, fraction, seed and variant to identify one run. The manifest binds the chosen epoch, K/G training means and scales, prediction digest and checkpoint digest. The reproducibility script regenerates each seed-specific training DOS permutation with the repository's original shuffler. It hashes the assigned rows and the label mask using the training implementation. The Structure arm masks all spectra even though the original row map is retained.

See protocol.json for shared settings and baseline windows. The original entry point is crystal_dos_low_label_loco_v1.py at the repository root. historical_to_published.diff documents the two lines added for the AFLOW SOAP directory argument after MP training. The two code versions have identical training and selection logic. The parent directory documents the original model, command line, input schemas and environment. Its training dependencies are distinct from the offline analysis dependencies.

## Scope

The release supports numerical analysis from derived records. Repeating the original fits would also require source structures, spectra, targets, graph caches or equivalent preprocessing, and training artifacts. Repeating inference requires fitted checkpoints. The MC3D run metrics allow independent recalculation of the point differences. The material error vectors needed to resample the external intervals are unavailable in this release. Validation composition intervals are recomputed directly from the supplied errors.
