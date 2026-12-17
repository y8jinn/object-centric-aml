"""Provide the original link-level Cycle context helpers used by generalized paths."""
import bisect, collections, numpy as np
def safe_median(values):
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(np.median(array)) if len(array) else np.nan


def safe_mean(values):
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    return float(np.mean(array)) if len(array) else np.nan


def route_values(route: tuple[str, ...], histories: dict, window: int) -> dict:
    pairs = [(route[i], route[(i + 1) % 5]) for i in range(5)]
    first = [histories[p][0][0] for p in pairs]
    anchor = max(first)
    ages, prior_counts, recencies, steps, amounts = [], [], [], [], []
    new_flags, recent_flags = [], []
    for pair, first_step in zip(pairs, first):
        pair_steps, pair_amounts = histories[pair]
        latest = bisect.bisect_right(pair_steps, anchor) - 1
        if latest < 0:
            raise RuntimeError("A structural cycle edge was absent at its closure anchor")
        selected_step = pair_steps[latest]
        start = bisect.bisect_left(pair_steps, selected_step)
        same_step = np.asarray(pair_amounts[start:latest + 1], dtype=float)
        valid_amounts = same_step[np.isfinite(same_step) & (same_step > 0)]
        amounts.append(float(np.median(valid_amounts)) if len(valid_amounts) else np.nan)
        ages.append(anchor - first_step)
        prior_counts.append(bisect.bisect_left(pair_steps, anchor - window))
        recencies.append(anchor - selected_step)
        steps.append(selected_step)
        new_flags.append(first_step >= anchor - window)
        recent_flags.append(selected_step >= anchor - window)
    amount_array = np.asarray(amounts, dtype=float)
    if np.isfinite(amount_array).all() and np.all(amount_array > 0):
        amount_minmax = float(amount_array.min() / amount_array.max())
        amount_cv = float(amount_array.std() / amount_array.mean())
        log_amounts = np.log1p(amount_array)
        amount_adjacent = float(np.median(np.abs(log_amounts - np.roll(log_amounts, -1))))
    else:
        amount_minmax = amount_cv = amount_adjacent = np.nan
    return {
        "cy5_new_pair_ratio_mean": sum(new_flags) / 5,
        "cy5_prior_pair_count_median": safe_median(prior_counts),
        "cy5_relationship_age_median": safe_median(ages),
        "cy5_pair_recency_median": safe_median(recencies),
        "cy5_amount_minmax_ratio_median": amount_minmax,
        "cy5_amount_cv_median": amount_cv,
        "cy5_amount_adjacent_logdiff_median": amount_adjacent,
        "cy5_step_span_median": float(max(steps) - min(steps)),
        "cy5_modal_step_edge_fraction_mean": max(collections.Counter(steps).values()) / 5,
        "cy5_recent_edge_fraction_mean": sum(recent_flags) / 5,
        "cy5_prior_pair_count_max_median": float(max(prior_counts)),
    }


