"""Original official metric evaluation (strict no point adjustment).

Calls standard official libraries directly without custom accelerated overrides:
  - scikit-learn: ACC, Precision, Recall, Point F1, AUC-ROC, AUC-PR
  - Official TSB-AD (`TSB_AD.evaluation.basic_metrics.basic_metricor`):
      RangeAUC_volume_opt -> VUS-ROC, VUS-PR (buffer=200, thre=250)
  - Official VUS (`vus.utils.metrics.metricor`):
      RangeAUC -> Range-AUC-ROC, Range-AUC-PR (window=200)
  - Official affiliation (`affiliation-metrics-py`): Aff-F1
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def _import_tsb_ad_vus():
    """Import official TSB-AD basic_metricor for VUS-ROC / VUS-PR."""
    try:
        from TSB_AD.evaluation.basic_metrics import basic_metricor
        return basic_metricor
    except ImportError as exc:
        raise ImportError(
            'Official TSB-AD package is required to compute primary VUS-ROC / VUS-PR metrics. '
            'Install from https://github.com/TheDatumOrg/TSB-AD (e.g., `pip install -e ./TSB-AD`).'
        ) from exc


def _import_official_range_auc():
    """Import official VUS metricor for Range-AUC-ROC / Range-AUC-PR.

    Note: TSB-AD's `basic_metricor.RangeAUC` can raise ZeroDivisionError on
    extended anomaly segments, so Range-AUC uses the official `vus` library.
    """
    try:
        from vus.utils.metrics import metricor
        return metricor
    except ImportError:
        return None


def _import_official_affiliation():
    try:
        from affiliation.generics import convert_vector_to_events
        from affiliation.metrics import pr_from_events
        return convert_vector_to_events, pr_from_events
    except ImportError:
        return None, None


def _minmax_scale(scores):
    s_min, s_max = float(np.min(scores)), float(np.max(scores))
    if s_max > s_min:
        return (scores - s_min) / (s_max - s_min)
    return np.zeros_like(scores, dtype=np.float64)


def check_metric_dependencies(require_all_metrics=False):
    """Verify required official evaluation libraries upfront before running inference."""
    _import_tsb_ad_vus()
    if require_all_metrics:
        if _import_official_range_auc() is None:
            raise ImportError(
                'Official `vus` package is required when --require_all_metrics is set '
                '(for Range-AUC-ROC / Range-AUC-PR). Install from https://github.com/TheDatumOrg/VUS.'
            )
        convert_fn, aff_fn = _import_official_affiliation()
        if convert_fn is None or aff_fn is None:
            raise ImportError(
                'Official `affiliation` package is required when --require_all_metrics is set '
                '(for Aff-F1). Install from https://github.com/ahstat/affiliation-metrics-py.'
            )


def evaluate_scores(
    gt,
    raw_scores,
    threshold,
    segment_ends=None,
    vus_buffer=200,
    vus_thre=250,
    require_all_metrics=False,
):
    """Evaluate continuous anomaly scores and leak-free thresholded predictions (strict no-PA).

    Multi-segment benchmarks (e.g., HAI) are evaluated per independent recording
    and aggregated by segment length.
    """
    y = np.asarray(gt, dtype=np.int64).reshape(-1)
    raw = np.asarray(raw_scores, dtype=np.float64).reshape(-1)
    if y.shape != raw.shape:
        raise ValueError(f'Shape mismatch: labels {y.shape} vs scores {raw.shape}')
    if not np.isfinite(raw).all():
        raise ValueError('Non-finite anomaly scores encountered')

    pred = (raw > float(threshold)).astype(np.int64)
    ends = (
        [len(y)]
        if segment_ends is None
        else [int(e) for e in np.asarray(segment_ends).reshape(-1)]
    )
    if not ends or ends[-1] != len(y):
        raise ValueError('segment_ends must cover all evaluated points')

    # 1. Standard point-wise and continuous ranking metrics (scikit-learn)
    acc = float(accuracy_score(y, pred))
    precision, recall, point_f1, _ = precision_recall_fscore_support(
        y, pred, average='binary', zero_division=0
    )
    auc_roc = float(roc_auc_score(y, raw))
    auc_pr = float(average_precision_score(y, raw))

    results = {
        'ACC': acc,
        'Precision': float(precision),
        'Recall': float(recall),
        'Point_F1': float(point_f1),
        'AUC_ROC': auc_roc,
        'AUC_PR': auc_pr,
    }

    scaled = _minmax_scale(raw)

    # 2. Primary metrics: Official TSB-AD VUS-ROC and VUS-PR (required; never silently skipped)
    tsb_metricor = _import_tsb_ad_vus()()
    vus_parts, start = [], 0
    for end in ends:
        yy, ss = y[start:end], scaled[start:end]
        if len(np.unique(yy)) == 2:
            _, _, _, _, vus_roc, vus_pr = tsb_metricor.RangeAUC_volume_opt(
                labels_original=yy,
                score=ss,
                windowSize=vus_buffer,
                thre=vus_thre,
            )
            vus_parts.append((end - start, float(vus_roc), float(vus_pr)))
        start = end
    vus_total = sum(n for n, _, _ in vus_parts)
    if vus_total > 0:
        results['VUS_ROC'] = sum(n * a for n, a, _ in vus_parts) / vus_total
        results['VUS_PR'] = sum(n * b for n, _, b in vus_parts) / vus_total

    # 3. Official VUS Range-AUC-ROC and Range-AUC-PR
    range_metricor_cls = _import_official_range_auc()
    if range_metricor_cls is not None:
        rm = range_metricor_cls()
        range_parts, start = [], 0
        for end in ends:
            yy, ss = y[start:end], scaled[start:end]
            if len(np.unique(yy)) == 2:
                ra_roc, ra_pr = rm.RangeAUC(
                    labels=yy, score=ss, window=vus_buffer, plot_ROC=True
                )[:2]
                range_parts.append((end - start, float(ra_roc), float(ra_pr)))
            start = end
        r_total = sum(n for n, _, _ in range_parts)
        if r_total > 0:
            results['Range_AUC_ROC'] = sum(n * a for n, a, _ in range_parts) / r_total
            results['Range_AUC_PR'] = sum(n * b for n, _, b in range_parts) / r_total
    elif require_all_metrics:
        raise ImportError(
            'Official `vus` package is required for Range-AUC-ROC / Range-AUC-PR. '
            'Install from https://github.com/TheDatumOrg/VUS.'
        )
    else:
        print(
            '[Info] Optional official `vus` package not installed; skipping Range-AUC-ROC / Range-AUC-PR. '
            'Install from https://github.com/TheDatumOrg/VUS if needed.'
        )

    # 4. Official Affiliation F1
    convert_fn, aff_fn = _import_official_affiliation()
    if convert_fn is not None and aff_fn is not None:
        parts, start = [], 0
        for end in ends:
            yy, pp = y[start:end], pred[start:end]
            if len(np.unique(yy)) == 2:
                out = aff_fn(convert_fn(pp), convert_fn(yy), (0, len(yy)))
                p_val, r_val = float(out['precision']), float(out['recall'])
                aff_f1 = (
                    0.0
                    if (not np.isfinite(p_val) or (p_val + r_val) == 0.0)
                    else 2.0 * p_val * r_val / (p_val + r_val)
                )
                parts.append((end - start, aff_f1))
            start = end
        total_len = sum(n for n, _ in parts)
        if total_len > 0:
            results['Aff_F1'] = sum(n * v for n, v in parts) / total_len
    elif require_all_metrics:
        raise ImportError(
            'Official `affiliation` package is required for Aff-F1. '
            'Install from https://github.com/ahstat/affiliation-metrics-py.'
        )
    else:
        print(
            '[Info] Optional package `affiliation` not installed; skipping Aff-F1. '
            'Install from https://github.com/ahstat/affiliation-metrics-py if needed.'
        )

    return results
