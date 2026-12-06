#!/usr/bin/env python3
"""
Completeness and purity of the top-ranked CCG identification, as a function of the
luminosity measure delta_mstar_z and of the detection threshold theta_det.

This supersedes plotting/plot_completeness_purity.py for UQ runs (see the note there).

Definitions
-----------
- Identified CCG: the top-ranked candidate of an image, provided its probability
  (``max_probability`` in evaluation_results.csv) is >= theta_det. Images whose
  top-ranked candidate falls below theta_det receive no identification.
- Match: the top-ranked candidate lies within 10 px of ANY of the image's CCG targets
  (``matches_any_target``, written by test.py), so either member of a merging pair counts.
- Completeness(theta) = matched identifications / all images
- Purity(theta)       = matched identifications / images with an identification
- Without a threshold (theta = 0) every image has an identification and
  completeness = purity.

Completeness can only fall as theta_det rises, so it is drawn as a continuous surface over
0 <= theta_det <= theta_max. Purity barely depends on theta_det and is noisy in sparse
bins, so it is drawn only at the adopted detection threshold.

Non-UQ runs have no probabilities; for those only the no-threshold value is reported
and no figure is made.

Outputs (in output_dir)
-----------------------
- completeness_purity_threshold.{png,pdf}     figure vs delta_mstar_z
- completeness_purity_threshold_bins.csv      per-bin counts for every threshold step
- completeness_purity_threshold_sweep.csv     overall completeness / purity vs threshold

Usage
-----
    python plotting/plot_completeness_purity_threshold.py <evaluation_results.csv> \\
        <bcg_csv> <output_dir> [--detection_threshold 0.5]
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt


# Paper style (matches figs/Dmstar_distribution.pdf in the paper repository)
STYLE = {
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
    'font.size': 14, 'axes.labelsize': 18, 'axes.titlesize': 20,
    'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14,
    'axes.linewidth': 1.2,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.size': 6, 'ytick.major.size': 6,
    'xtick.major.width': 1.2, 'ytick.major.width': 1.2,
    'xtick.minor.visible': False, 'ytick.minor.visible': False,
    'pdf.fonttype': 42,
}
GREEN_LINE = '#0e4f27'
BLUE = '#2E86AB'
AX_W, AX_H = 5.425, 3.081          # axes box in inches (same as Dmstar_distribution.pdf)


# ----------------------------------------------------------------------------- metrics

def load_evaluation(evaluation_csv, bcg_csv=None):
    """Load evaluation results and attach delta_mstar_z from the BCG truth table.

    delta_mstar_z is taken from the first target row of each cluster, as in the
    original completeness/purity plot.
    """
    df = pd.read_csv(evaluation_csv)
    if 'delta_mstar_z' not in df.columns:
        if bcg_csv is None or not os.path.exists(bcg_csv):
            raise FileNotFoundError(f"BCG catalog with delta_mstar_z not found: {bcg_csv}")
        bcg = pd.read_csv(bcg_csv)
        df['delta_mstar_z'] = df['cluster_name'].map(
            bcg.groupby('Cluster name')['delta_mstar_z'].first())
    return df


def overall_metrics(match, ptop, theta):
    """Overall completeness, purity and identification counts at one threshold.

    Args:
        match: bool array, top-ranked candidate matches any target
        ptop:  float array, probability of the top-ranked candidate (NaN = none)
        theta: detection threshold
    Returns:
        dict with n_images, n_identified, n_matched, completeness, purity (percent)
    """
    match = np.asarray(match, dtype=bool)
    ident = np.nan_to_num(np.asarray(ptop, dtype=float), nan=-np.inf) >= theta
    hit = ident & match
    n, n_id, k = len(match), int(ident.sum()), int(hit.sum())
    return dict(theta_det=theta, n_images=n, n_identified=n_id, n_matched=k,
                completeness=100.0 * k / n if n else np.nan,
                purity=100.0 * k / n_id if n_id else np.nan)


def wilson_interval(k, n, z=1.0):
    """Wilson binomial interval (z=1 gives 68%). Returns (lo, hi) as fractions."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    den = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return c - h, c + h


def binned_counts(x, match, ptop, thetas, n_bins=15):
    """Per-bin counts for each threshold, using equal-width bins in x.

    Returns dict with edges, bin_median, n_all (n_bins,), and K, NID (len(thetas), n_bins):
    matched identifications and identifications per bin.
    """
    x = np.asarray(x, dtype=float)
    match = np.asarray(match, dtype=bool)
    p = np.nan_to_num(np.asarray(ptop, dtype=float), nan=-np.inf)
    edges = np.linspace(np.nanmin(x), np.nanmax(x), n_bins + 1)
    idx = np.clip(np.digitize(x, edges) - 1, 0, n_bins - 1)
    idx[~np.isfinite(x)] = -1
    n_all = np.array([(idx == b).sum() for b in range(n_bins)])
    med = np.array([np.median(x[idx == b]) if n_all[b] else np.nan for b in range(n_bins)])
    K = np.zeros((len(thetas), n_bins), dtype=int)
    NID = np.zeros((len(thetas), n_bins), dtype=int)
    for i, t in enumerate(thetas):
        ident = p >= t
        for b in range(n_bins):
            sel = idx == b
            NID[i, b] = (ident & sel).sum()
            K[i, b] = (ident & match & sel).sum()
    return dict(edges=edges, bin_median=med, n_all=n_all, K=K, NID=NID)


# ----------------------------------------------------------------------------- plot

def plot_completeness_purity_threshold(evaluation_csv, output_dir, bcg_csv=None,
                                       detection_threshold=0.5, theta_max=0.6,
                                       n_thresholds=61, n_bins=15, n_min=8):
    """Make the completeness/purity figure and tables for one run.

    Args:
        evaluation_csv: path to evaluation_results.csv from test.py
        output_dir: directory for figures and CSV files
        bcg_csv: BCG truth table with 'Cluster name' and 'delta_mstar_z'
        detection_threshold: adopted theta_det (highlighted lines)
        theta_max: upper end of the completeness surface
        n_thresholds: number of threshold steps in the surface
        n_bins: number of equal-width delta_mstar_z bins
        n_min: bins with fewer images in the relevant denominator are not drawn
    Returns:
        dict of overall metrics at detection_threshold (or at no threshold for non-UQ runs)
    """
    os.makedirs(output_dir, exist_ok=True)
    df = load_evaluation(evaluation_csv, bcg_csv)
    match = df['matches_any_target'].astype(bool).to_numpy()

    if 'max_probability' not in df.columns:
        res = overall_metrics(match, np.ones(len(df)), 0.0)
        print("No max_probability column (non-UQ run): only the no-threshold value is defined.")
        print(f"Top-ranked match rate (completeness = purity): {res['completeness']:.1f}% "
              f"({res['n_matched']}/{res['n_images']})")
        return res

    ptop = df['max_probability'].to_numpy()

    # overall sweep table
    sweep_thetas = np.round(np.arange(0.0, 0.8001, 0.01), 2)
    sweep = pd.DataFrame([overall_metrics(match, ptop, t) for t in sweep_thetas])
    sweep.round(3).to_csv(os.path.join(output_dir, 'completeness_purity_threshold_sweep.csv'),
                          index=False)

    # binned surface
    thetas = np.linspace(0, theta_max, n_thresholds)
    bc = binned_counts(df['delta_mstar_z'], match, ptop, thetas, n_bins)
    hb = binned_counts(df['delta_mstar_z'], match, ptop, [detection_threshold], n_bins)
    n_all, xmed = bc['n_all'], bc['bin_median']
    comp = 100.0 * bc['K'] / np.maximum(n_all, 1)
    shown = n_all >= n_min
    k5, nid5 = hb['K'][0], hb['NID'][0]
    res = overall_metrics(match, ptop, detection_threshold)

    rows = []
    for i, t in enumerate(thetas):
        for b in range(n_bins):
            rows.append(dict(theta_det=round(t, 3), bin_lo=round(bc['edges'][b], 3),
                             bin_hi=round(bc['edges'][b + 1], 3),
                             bin_median=round(xmed[b], 3) if n_all[b] else None,
                             n_images=int(n_all[b]), n_identified=int(bc['NID'][i, b]),
                             n_matched=int(bc['K'][i, b]),
                             completeness=round(comp[i, b], 1) if n_all[b] else None,
                             purity=round(100.0 * bc['K'][i, b] / bc['NID'][i, b], 1)
                             if bc['NID'][i, b] else None))
    pd.DataFrame(rows).to_csv(os.path.join(output_dir, 'completeness_purity_threshold_bins.csv'),
                              index=False)

    if shown.sum() < 2:
        print("Too few populated bins to draw the completeness/purity figure.")
        return res

    with mpl.rc_context(STYLE):
        cmap = mpl.colors.LinearSegmentedColormap.from_list(
            'comp', [mpl.colormaps['Greens'](0.06), mpl.colormaps['Greens'](0.72)])
        norm = mpl.colors.Normalize(0, theta_max)
        L, B, R, T = 0.9, 0.7, 1.0, 0.5            # margins (inches), trimmed on save
        fig = plt.figure(figsize=(L + AX_W + R, B + AX_H + T))
        W, H = fig.get_figwidth(), fig.get_figheight()
        ax = fig.add_axes([L / W, B / H, AX_W / W, AX_H / H])

        xs = xmed[shown]
        for i in range(len(thetas) - 1):
            c = cmap(norm(0.5 * (thetas[i] + thetas[i + 1])))
            ax.fill_between(xs, comp[i, shown], comp[i + 1, shown], color=c, lw=0.3, ec=c,
                            zorder=1)

        dx = 0.012                       # small offset so the two sets of error bars don't overlap

        def line(xv, k, n, color, label):
            v = 100.0 * k / n
            lo, hi = wilson_interval(k, n)
            yerr = np.clip([v - 100 * lo, 100 * hi - v], 0, None)   # guard rounding at 0% / 100%
            ax.errorbar(xv, v, yerr=yerr, color=color, lw=2.0,
                        elinewidth=1.2, capsize=3, capthick=1.2, zorder=5, label=label)

        thr = f'{detection_threshold:g}'
        line(xs - dx, k5[shown], n_all[shown], GREEN_LINE,
             rf'Completeness at $\theta_{{\rm det}}={thr}$ ({res["completeness"]:.1f}%)')
        okp = shown & (nid5 >= n_min)
        if okp.any():
            line(xmed[okp] + dx, k5[okp], nid5[okp], BLUE, rf'Purity ({res["purity"]:.1f}%)')

        ax.set_xlim(xs.min() - 0.08, xs.max() + 0.08)
        ax.set_ylim(0, 105)
        ax.set_xlabel(r'$\delta m_{zb}{*}$')
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Completeness and Purity')
        ax.xaxis.set_major_locator(mpl.ticker.MultipleLocator(0.5))
        ax.grid(True, ls='--', lw=0.6, alpha=0.3)
        ax.set_axisbelow(True)
        leg = ax.legend(loc='lower left', frameon=True, fancybox=False, edgecolor='k',
                        framealpha=1.0, borderaxespad=0.5)
        leg.get_frame().set_linewidth(0.8)

        cax = fig.add_axes([(L + AX_W + 0.05) / W, B / H, 0.14 / W, AX_H / H])
        cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax)
        if detection_threshold <= theta_max:
            cax.axhline(detection_threshold, color='white', lw=3.0)
            cax.axhline(detection_threshold, color=GREEN_LINE, lw=1.6)
        cax.tick_params(labelsize=11)
        cb.set_label(r'Detection threshold, $\theta_{\rm det}$', fontsize=12)

        for ext in ['png', 'pdf']:
            fig.savefig(os.path.join(output_dir, f'completeness_purity_threshold.{ext}'),
                        dpi=200, bbox_inches='tight', pad_inches=0.03)
        plt.close(fig)

    print(f"theta_det = {detection_threshold:g}: completeness {res['completeness']:.1f}% "
          f"({res['n_matched']}/{res['n_images']}), purity {res['purity']:.1f}% "
          f"({res['n_matched']}/{res['n_identified']})")
    nt = overall_metrics(match, ptop, 0.0)
    print(f"No threshold: completeness = purity = {nt['completeness']:.1f}%")
    print(f"Saved completeness_purity_threshold.(png|pdf) and CSV tables to {output_dir}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('evaluation_csv')
    ap.add_argument('bcg_csv')
    ap.add_argument('output_dir')
    ap.add_argument('--detection_threshold', type=float, default=0.5)
    ap.add_argument('--theta_max', type=float, default=0.6)
    ap.add_argument('--n_bins', type=int, default=15)
    ap.add_argument('--n_min', type=int, default=8)
    a = ap.parse_args()
    plot_completeness_purity_threshold(a.evaluation_csv, a.output_dir, a.bcg_csv,
                                       detection_threshold=a.detection_threshold,
                                       theta_max=a.theta_max, n_bins=a.n_bins, n_min=a.n_min)


if __name__ == '__main__':
    main()
