"""Recompute MP holdout results for SI Section S11 without model weights or network access."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = {'lowlabel_full_correct': 'Paired', 'lowlabel_structure': 'Structure',
        'lowlabel_full_shuffled': 'Shuffled'}
KEY = ['budget', 'target', 'arm']


def load(root):
    folder = root / 'mp_holdout'
    for line in (folder / 'SHA256SUMS.txt').read_text().splitlines():
        digest, name = line.split('  ')
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Checksum mismatch for {name}. Use the published file bytes.')
    membership = pd.read_csv(root / 'membership.csv.gz').query("resource == 'MP'")
    runs = pd.read_csv(root / 'validation_runs.csv', float_precision='round_trip').query("resource == 'MP'").copy()
    runs['arm'] = runs.variant.map(ARMS)
    runs['budget'] = runs.fraction.str[-3:].astype(int)
    assert len(runs) == 243 and runs.label_repeat.eq(0).all()
    assert runs.groupby(['fold', 'budget']).label_membership_sha256.nunique().eq(1).all()
    assert runs.groupby(['fold', 'budget', 'seed']).arm.nunique().eq(3).all()
    test = membership[membership.split == 'test']
    assert len(test) == test.material_id.nunique() == 5726
    assert (test.dos_row < 0).sum() == 822
    errors = pd.read_csv(folder / 'signed_errors.csv.gz', float_precision='round_trip')
    assert len(errors) == 154602 and not errors.duplicated(['run_id', 'material_id']).any()
    sample = errors.merge(runs, on='run_id', validate='m:1')
    sample = sample.merge(test[['fold', 'material_id']], on=['fold', 'material_id'], validate='m:1')
    assert len(sample) == len(errors) and sample.groupby('material_id').size().eq(27).all()
    assert sample.groupby(['material_id', 'budget', 'arm']).seed.nunique().eq(3).all()
    z = pd.concat([sample[['run_id', 'material_id', 'fold', 'seed', 'arm', 'budget']].assign(
        target=t, error=sample[t+'_error_GPa'], sd=sample['normalizer_'+t+'_sd']) for t in 'KG'],
        ignore_index=True)
    assert np.isfinite(z.error).all() and z.sd.gt(0).all()
    z['ae'] = z.error.abs()
    z['sq'] = z.error**2
    z['scaled'] = z.ae / z.sd
    return z, membership


def bootstrap(effects):
    # The same indices are used for the 12 columns. Rows are already averaged over seeds.
    gen = np.random.Generator(np.random.PCG64(20260929))
    draws = np.zeros((10000, effects.shape[1]))
    for _, part in effects.groupby(level='fold', sort=True):
        matrix = part.to_numpy()
        n = len(matrix)
        for start in range(0, len(draws), 100):
            idx = gen.integers(n, size=(100, n))
            draws[start:start+100] += matrix[idx].sum(axis=1)
    return np.quantile(draws / len(effects), [.025, .975], axis=0)


def main(root, out):
    folder = root / 'mp_holdout'
    if out.resolve() == folder.resolve():
        raise ValueError('Choose a separate output directory.')
    out.mkdir(parents=True, exist_ok=True)
    z, members = load(root)
    ref = pd.read_csv(folder / 'reference_summary.csv', float_precision='round_trip').set_index(['scope', 'target'])

    def check(df, name, keys):
        expected = pd.read_csv(folder / name, dtype={'scope': str}, float_precision='round_trip')
        actual = df[expected.columns].sort_values(keys).reset_index(drop=True)
        pd.testing.assert_frame_equal(actual, expected.sort_values(keys).reset_index(drop=True),
                                      check_dtype=False, atol=1e-9, rtol=1e-12)
        actual.to_csv(out / name, index=False)
        print(f'OK {name} ({len(actual)} rows)')

    def summarize(extra):
        g = z.groupby(KEY + extra)
        a = g.agg(n_materials=('material_id', 'nunique'), MAE=('ae', 'mean'), mse=('sq', 'mean')).reset_index()
        a['RMSE'] = np.sqrt(a.mse)
        scopes = a.fold if 'fold' in extra else ['all_holdouts']*len(a)
        var = ref.loc[list(zip(scopes, a.target)), 'variance_GPa2'].to_numpy()
        a['R2'] = 1 - a.mse / var
        return a

    runs = summarize(['fold', 'seed', 'run_id'])
    runs['joint_standardized_MAE'] = runs.run_id.map(z.groupby('run_id').scaled.mean())
    check(runs, 'run_metrics.csv', ['run_id', 'target'])
    check(summarize(['seed']), 'seed_metrics.csv', KEY+['seed'])
    folds = summarize(['fold'])
    check(folds, 'fold_metrics.csv', KEY+['fold'])
    scores = summarize([]).merge(folds.groupby(KEY).MAE.mean().rename('macro_MAE').reset_index(), on=KEY)
    check(scores, 'metrics.csv', KEY)

    per_id = z.groupby(['fold', 'material_id']+KEY).ae.mean().unstack(KEY).sort_index()
    per_run = runs.pivot(index=['fold', 'seed'], columns=KEY, values='MAE')
    comparisons = [(b,t,c) for b in (1,5,10) for t in 'KG' for c in ('Structure','Shuffled')]
    effects = pd.DataFrame({(b,t,c): per_id[b,t,'Paired'] - per_id[b,t,c] for b,t,c in comparisons})
    effects.columns.names = ['budget','target','control']
    assert effects.shape == (5726,12) and effects.notna().all().all()
    byfold = effects.groupby(level='fold').mean()
    check(byfold.T.rename_axis(columns=None).reset_index(), 'fold_differences.csv', ['budget','target','control'])
    low, high = bootstrap(effects)
    rows = []
    for j,(b,t,c) in enumerate(comparisons):
        diff = effects[b,t,c]
        delta = diff.mean()
        r = per_run[b,t,'Paired']-per_run[b,t,c]
        f = byfold[b,t,c]
        rows.append(dict(budget=b, target=t, control=c, n_materials=len(diff), delta=delta,
                         relative_reduction_pct=-100*delta/per_id[b,t,c].mean(), lo=low[j], hi=high[j],
                         macro_delta=f.mean(), fold_wins=(f<0).sum(), run_wins=(r<0).sum(),
                         run_q25=r.quantile(.25), run_median=r.median(), run_q75=r.quantile(.75),
                         material_wins=(diff<0).sum()))
    check(pd.DataFrame(rows), 'contrasts.csv', ['budget','target','control'])

    # Cluster 09 was investigated after scoring. Keep all nine clusters in the primary analysis.
    flag = pd.read_csv(folder / 'nitrogen_flag.csv')
    u = members[members.fold == 'loco_09'].merge(flag, on='material_id', validate='1:1')
    assert len(u) == 10682
    groups = {'holdout_09': u.split == 'test', 'train_09': u.split == 'train', 'train_09_5pct': u.label_5 == 1}
    counts = [(k,int(v.sum()),int(u.loc[v,'contains_N'].sum())) for k,v in groups.items()]
    pd.DataFrame(counts, columns=['group','materials','with_nitrogen']).to_csv(out/'composition.csv',index=False)
    print(counts)
    z['scope'] = np.where(z.fold.eq('loco_09'), '09', '01-08')
    z['over'] = z.error > 0
    bias = z.groupby(['scope']+KEY).agg(n=('material_id','nunique'), rows=('error','size'),
            bias=('error','mean'), mae=('ae','mean'), over_fraction=('over','mean'), over_count=('over','sum')).reset_index()
    def mean_target(s,t):
        if s == '09':
            return ref.loc[('loco_09', t),'mean_GPa']
        a = ref.xs(t,level='target').loc[[f'loco_{i:02}' for i in range(1,9)]]
        return np.average(a.mean_GPa,weights=a.n)
    bias['prediction'] = bias.bias + [mean_target(s,t) for s,t in zip(bias.scope,bias.target)]
    check(bias, 'bias.csv', ['scope']+KEY)
    bias.to_csv(out/'bias_with_counts.csv',index=False)
    print('Verified MP holdout statistics for S11 including Tables S15 and S16.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True, help='Root of Crystal-DOS-ResearchData')
    parser.add_argument('--out', type=Path, required=True, help='Directory for recomputed CSV files')
    args = parser.parse_args()
    main(args.data / 'jctc_20261215', args.out)
