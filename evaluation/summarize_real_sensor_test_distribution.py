"""Summarize variation across windows and releases from explicitly saved predictions."""
import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from datasets.real_responses import fresh_output

import torch


def score(pred, true, mask):
    a, b = pred[mask > .5].double(), true[mask > .5].double()
    if not a.numel() or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('Empty or nonfinite held-out predictions or targets')
    diff = a-b
    ac, bc = a-a.mean(), b-b.mean()
    denominator = float(ac.norm()*bc.norm())
    return dict(mae=float(diff.abs().mean()), rmse=float(diff.square().mean().sqrt()),
                pearson=float((ac*bc).sum())/denominator if denominator > 1e-12 else float('nan'),
                points=a.numel())


def summarize(records, metadata, unit):
    row = dict(metadata, statistic_unit=unit, units=len(records), std_ddof=1,
               pearson_rule='flatten held-out responses within each unit; undefined correlations excluded with counts')
    for metric in ('mae', 'rmse', 'pearson'):
        values = [r[metric] for r in records if math.isfinite(r[metric])]
        mean = statistics.fmean(values) if values else float('nan')
        std = statistics.stdev(values) if len(values) > 1 else float('nan')
        row.update({f'{metric}_valid_units':len(values), f'{metric}_undefined_units':len(records)-len(values),
                    f'{metric}_mean':mean, f'{metric}_std':std,
                    f'{metric}_mean_std': f'{mean:.4f} ± {std:.4f}' if len(values)>1 else (f'{mean:.4f}' if values else '')})
    return row


def distribution(cached, metadata):
    pred, true, mask = (cached[k] for k in ('pred', 'true', 'mask'))
    if pred.ndim != 3 or pred.shape != true.shape or pred.shape != mask.shape:
        raise ValueError('Expected matching [windows, time, sensors] shapes')
    index = cached['index']
    if len(index) != pred.shape[0] or len({tuple(k) for k in index}) != len(index):
        raise ValueError('Window indices are duplicated or incomplete')
    expected_mask = torch.zeros_like(mask)
    expected_mask[..., cached['hidden']] = 1
    if not torch.equal(mask, expected_mask):
        raise ValueError('Mask does not match held-out sensors')
    windows, groups = [], defaultdict(list)
    for i, (experiment, start) in enumerate(index):
        windows.append(dict(metadata, window_index=i, experiment=experiment, window_start=start,
                            **score(pred[i], true[i], mask[i])))
        groups[experiment].append(i)
    experiments = [dict(metadata, experiment=exp, windows=len(indices),
                        **score(pred[indices], true[indices], mask[indices])) for exp, indices in sorted(groups.items())]
    return (windows, experiments, summarize(windows, metadata, 'test_window'),
            summarize(experiments, metadata, 'test_experiment_evaluated_windows'))


def write_table(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k:'' if isinstance(v,float) and not math.isfinite(v) else v for k,v in row.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True, help='Run matrix with explicitly saved predictions')
    parser.add_argument('--outdir', type=Path)
    parser.add_argument('--models', default='lift,lmo,recfno,resnet')
    parser.add_argument('--observed-counts', default='8,5,3')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--mask-seed', type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    models = args.models.split(',')
    observed = [int(n) for n in args.observed_counts.split(',')]
    if len(set(models)) != len(models) or len(set(observed)) != len(observed):
        raise ValueError('Duplicate model or setting')
    all_windows, all_experiments, window_summary, experiment_summary, audit = [], [], [], [], []
    reference = {}
    for obs in observed:
        for model in models:
            run = args.run_root / f'{model}_obs{obs}_seed{args.seed}_mask{args.mask_seed}'
            path = run / 'test_predictions.pt'
            with (run/'summary.csv').open(encoding='utf-8-sig', newline='') as stream:
                summaries = list(csv.DictReader(stream))
            if len(summaries)!=1:
                raise ValueError(f'Expected one summary row: {run}')
            summary = summaries[0]
            for key, value in dict(model=model, observed_count=obs, seed=args.seed, mask_seed=args.mask_seed).items():
                if str(summary[key]) != str(value):
                    raise ValueError(f'Run key mismatch: {run} {key}')
            cached = torch.load(path, map_location='cpu', weights_only=False)
            for key in ('signature','input_sha256'):
                if not summary.get(key) or cached[key] != summary[key]:
                    raise ValueError(f'Prediction identity mismatch: {run} {key}')
            n_sensors = len(cached["sensors"])
            if (cached["pred"].shape[0] != int(summary["test_windows"])
                    or cached["pred"].shape[-1] != n_sensors
                    or len(cached["hidden"]) != n_sensors - obs
                    or len(cached["hidden"]) != int(summary["reconstructed_count"])):
                raise ValueError(f"Window or held-out count mismatch: {run}")
            identity = (cached['input_sha256'], summary["layout_sha256"], cached['index'],
                        cached['hidden'], cached['sensors'])
            if obs in reference and identity != reference[obs]:
                raise ValueError(f'Test partition mismatch: {run}')
            reference[obs] = identity
            metadata = dict(model=model, observed_sensors=obs, heldout_sensors=n_sensors-obs,
                            seed=args.seed, mask_seed=args.mask_seed)
            global_metrics = score(cached['pred'], cached['true'], cached['mask'])
            for metric in ('mae','rmse','pearson'):
                value = global_metrics[metric]
                if not math.isfinite(value) or not math.isclose(value,float(summary[f'test_{metric}']),abs_tol=1e-5,rel_tol=1e-5):
                    raise ValueError(f'Prediction metric mismatch for {metric}: {run}')
            w, e, ws, es = distribution(cached, metadata)
            all_windows.extend(w); all_experiments.extend(e)
            window_summary.append(ws); experiment_summary.append(es)
            audit.append(dict(metadata, predictions=str(path.resolve()), signature=cached['signature'],
                input_sha256=cached['input_sha256'], windows=len(w), experiments=len(e),
                test_index_sha256=hashlib.sha256(json.dumps(cached['index']).encode()).hexdigest(),
                **{f'original_global_{k}':v for k,v in global_metrics.items()}))
            print(f'[OK] {model} obs{obs}: {len(w)} windows, {len(e)} experiments; window RMSE={ws["rmse_mean_std"]}', flush=True)
    out = args.outdir or args.run_root/'test_distribution'
    fresh_output(out)
    for filename, rows in [('window_metrics.csv',all_windows),('experiment_metrics.csv',all_experiments),
        ('test_window_mean_std.csv',window_summary),('test_experiment_mean_std.csv',experiment_summary),('source_audit.csv',audit)]:
        write_table(out/filename, rows)
    print(f'[Done] {out.resolve()}\nstd describes test-unit variation, not training-seed stability. Undefined Pearson counts are recorded.')


if __name__ == '__main__':
    main()
