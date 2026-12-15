# MP cluster holdouts · Supporting Information S11

Use the matching [research data](https://github.com/Nudt-Dc/Crystal-DOS-ResearchData/tree/main/jctc_20261215/mp_holdout). Download both complete repositories as ZIP archives or clone with `git -c core.autocrlf=false clone` to retain the published checksums. With the two repositories side by side, run from the Crystal-DOS root.

```sh
python -m pip install -r jctc_20261215/requirements-analysis.txt
python jctc_20261215/mp_holdout/reproduce_holdout.py --data ../Crystal-DOS-ResearchData --out ../mp-results
```

Tested with Python 3.12, NumPy 2.5.2 and pandas 3.0.5. The analysis runs offline on CPU with the released signed errors. It needs no model weights, MP credentials or DOS files.

The script checks file digests and membership, matches all 243 MP runs and compares seven recalculated tables with the archive. Use `metrics.csv` (MAE and macro_MAE) for Table S15 and `contrasts.csv` (delta, lo, hi) for Table S16. The latter uses 10,000 paired resamples within clusters. Absolute errors are averaged across seeds for each crystal before resampling. Negative differences favor Paired. See the data archive's `protocol.md` for the exact sampling and weighting rules.

For the post hoc analysis, see `composition.csv`, `bias_with_counts.csv` and the individual runs in `run_metrics.csv`. Compare Paired and Structure MAE within each scope, budget and target. The reference medians are supplied in `reference_summary.csv`. The separate validation and MC3D analyses use different samples and protocols.
