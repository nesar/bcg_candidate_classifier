#!/usr/bin/env python3
"""
Unit tests for the completeness / purity definitions in
plotting/plot_completeness_purity_threshold.py.

Run from the repository root:
    python -m pytest tests/test_completeness_purity_threshold.py -v
    (or: python tests/test_completeness_purity_threshold.py)

The inputs are small hand-written arrays whose answers can be checked by eye.
"""

import os
import sys
import tempfile

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from plotting.plot_completeness_purity_threshold import (  # noqa: E402
    overall_metrics, binned_counts, wilson_interval, plot_completeness_purity_threshold)

# Six images: top-ranked candidate probability and whether it matches a target.
PTOP = np.array([0.9, 0.7, 0.6, 0.45, 0.3, np.nan])   # last image has no candidates
MATCH = np.array([True, True, False, True, False, False])


def test_no_threshold_completeness_equals_purity():
    r = overall_metrics(MATCH[:5], PTOP[:5], 0.0)      # every image with a candidate identified
    assert r['n_identified'] == 5 and r['n_matched'] == 3
    assert r['completeness'] == r['purity'] == 60.0


def test_threshold_counts():
    r = overall_metrics(MATCH, PTOP, 0.5)
    # identified: 0.9, 0.7, 0.6 -> 3 images; matched among them: 2
    assert (r['n_images'], r['n_identified'], r['n_matched']) == (6, 3, 2)
    assert np.isclose(r['completeness'], 100 * 2 / 6)
    assert np.isclose(r['purity'], 100 * 2 / 3)


def test_image_without_candidates_is_never_identified():
    r = overall_metrics(MATCH, PTOP, 0.0)
    assert r['n_identified'] == 5                        # the NaN image is excluded
    assert r['n_images'] == 6


def test_completeness_never_increases_with_threshold():
    rng = np.random.default_rng(0)
    p = rng.uniform(0, 1, 500)
    m = rng.uniform(0, 1, 500) < p                       # higher p more often correct
    comps = [overall_metrics(m, p, t)['completeness'] for t in np.linspace(0, 0.9, 46)]
    assert np.all(np.diff(comps) <= 1e-12)


def test_binned_counts_sum_to_overall():
    x = np.array([-2.5, -2.4, -1.5, -1.4, -0.9, -0.8])
    thetas = [0.0, 0.5]
    bc = binned_counts(x, MATCH, PTOP, thetas, n_bins=3)
    assert bc['n_all'].sum() == 6
    for i, t in enumerate(thetas):
        r = overall_metrics(MATCH, PTOP, t)
        assert bc['K'][i].sum() == r['n_matched']
        assert bc['NID'][i].sum() == r['n_identified']


def test_wilson_interval_brackets_estimate_and_stays_in_unit_range():
    k = np.array([0, 3, 10])
    n = np.array([10, 10, 10])
    lo, hi = wilson_interval(k, n)
    p = k / n
    eps = 1e-12                                          # floating-point tolerance at 0 and 1
    assert np.all(lo <= p + eps) and np.all(p <= hi + eps)
    assert np.all(lo >= -eps) and np.all(hi <= 1 + eps)
    assert np.isclose(lo[0], 0.0) and np.isclose(hi[2], 1.0)   # 0/10 and 10/10 touch the edge
    assert hi[0] > 0.0 and lo[2] < 1.0                   # but still have non-zero width


def test_end_to_end_files_and_values():
    rng = np.random.default_rng(1)
    n = 200
    names = [f'CL{i:03d}' for i in range(n)]
    p = rng.uniform(0.2, 0.9, n)
    ev = pd.DataFrame(dict(cluster_name=names, matches_any_target=rng.uniform(0, 1, n) < p,
                           max_probability=p))
    bcg = pd.DataFrame({'Cluster name': names, 'delta_mstar_z': rng.uniform(-3, -0.5, n)})
    with tempfile.TemporaryDirectory() as d:
        ev.to_csv(os.path.join(d, 'evaluation_results.csv'), index=False)
        bcg.to_csv(os.path.join(d, 'bcg.csv'), index=False)
        res = plot_completeness_purity_threshold(os.path.join(d, 'evaluation_results.csv'), d,
                                                 os.path.join(d, 'bcg.csv'))
        for f in ['completeness_purity_threshold.png', 'completeness_purity_threshold.pdf',
                  'completeness_purity_threshold_bins.csv',
                  'completeness_purity_threshold_sweep.csv']:
            assert os.path.exists(os.path.join(d, f)), f
        expected = overall_metrics(ev.matches_any_target.values, p, 0.5)
        assert res['n_matched'] == expected['n_matched']
        sweep = pd.read_csv(os.path.join(d, 'completeness_purity_threshold_sweep.csv'))
        row0 = sweep[sweep.theta_det == 0.0].iloc[0]
        assert np.isclose(row0.completeness, row0.purity)


if __name__ == '__main__':
    tests = [v for k, v in dict(globals()).items() if k.startswith('test_') and callable(v)]
    for t in tests:
        t()
        print(f'PASS {t.__name__}')
    print(f'All {len(tests)} tests passed.')
