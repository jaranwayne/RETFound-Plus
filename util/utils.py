import warnings

import numpy as np
import torch
from lifelines import KaplanMeierFitter

# np.trapz was renamed to np.trapezoid in NumPy 2.0
_trapezoid = getattr(np, 'trapezoid', None) or getattr(np, 'trapz')


# ---------------------------------------------------------------------------
# Log-logistic survival head
# ---------------------------------------------------------------------------
def loglogistic_activation(mu_sig):
    """
    Map the 2-d network output to the log-logistic parameters (mu, log_sigma).

    mu is clipped to [-3, 3] (median survival time exp(mu) between ~0.05 and ~20 years) and
    sigma is bounded from below so that the prediction is not more precise than 1 / n of a year.
    :param mu_sig: tensor of shape (B, 2), column 0 -> mu, column 1 -> log(sigma) before bounding
    :return: mu, log_sigma
    """
    mu_sig = mu_sig.float()
    n = 12  # 1 / n is the fraction of the year in which at least p quantile of the distribution lies
    p = .95  # quantile
    mu = torch.clamp(mu_sig[:, 0], -3, 3)
    sig = torch.exp(mu_sig[:, 1])
    thrs = torch.log(1. / (2 * n) * (torch.exp(-mu) + torch.sqrt((2 * n) ** 2 + torch.exp(-2 * mu)))) \
        / np.log(p / (1 - p))
    log_sig = torch.log(thrs + torch.relu(sig - thrs))

    return mu, log_sig


def logistic_nll_loss(mu, log_sigma, x, d):
    """
    Negative log-likelihood of a log-logistic survival model with right-censored data.
    :param mu: location parameter of log(T)
    :param log_sigma: log of the scale parameter of log(T)
    :param x: observed time min(t, c) in years (must be > 0)
    :param d: event indicator (1 = event observed, 0 = censored)
    :return: mean NLL
    """
    mu = mu.float()
    log_sigma = log_sigma.float()
    x = x.float()
    d = d.float()
    x_scaled = (torch.log(x) - mu) / torch.exp(log_sigma)
    # softplus(-z) == log(1 + exp(-z)), numerically stable
    nll = x_scaled + d * log_sigma + (1 + d) * torch.nn.functional.softplus(-x_scaled)

    return torch.mean(nll)


# ---------------------------------------------------------------------------
# Censoring distribution (Kaplan-Meier estimate of G(t) = P(C > t))
# ---------------------------------------------------------------------------
def _censoring_km(times, events, censor_data=None):
    if censor_data is not None:
        return KaplanMeierFitter().fit(np.asarray(censor_data[0], dtype=np.float64),
                                       1 - np.asarray(censor_data[1], dtype=np.float64))
    return KaplanMeierFitter().fit(times, 1 - events)


# ---------------------------------------------------------------------------
# Integrated Brier score (IPCW)
# ---------------------------------------------------------------------------
def logistic_survival_fn_gen(location, scale):
    location = np.asarray(location, dtype=np.float64)
    scale = np.asarray(scale, dtype=np.float64)

    def logistic_survival_fn(t):
        return 1. / (1. + np.exp((np.log(t) - location) / scale))
    return logistic_survival_fn


def brier_score(t, event_times, events_observed, surv_prob_at_t, censor_data=None, kmf=None):
    event_times = np.asarray(event_times, dtype=np.float64)
    events_observed = np.asarray(events_observed, dtype=np.float64)
    if kmf is None:
        kmf = _censoring_km(event_times, events_observed, censor_data)

    surv_at_t = surv_prob_at_t(t)
    score = 0.
    # Subjects with an event before or at t: target 0, weight 1 / G(T_i)
    uncens_cond = np.logical_and(event_times <= t, events_observed > 0)
    uncens_t = event_times[uncens_cond]
    if uncens_t.size > 0:
        g_uncens = kmf.survival_function_at_times(uncens_t).values
        valid = g_uncens > 0
        score += np.sum(np.power(surv_at_t[uncens_cond][valid], 2) / g_uncens[valid])

    # Subjects still at risk after t: target 1, weight 1 / G(t)
    cens_cond = event_times > t
    g_t = kmf.survival_function_at_times(t).iloc[0]
    if g_t > 0:
        score += np.sum(np.power(1 - surv_at_t[cens_cond], 2) / g_t)

    return score / len(event_times)


def integrated_brier_score(survival_fn, event_times, events_observed, t_min=None, t_max=None, bins=100,
                           censor_data=None):
    event_times = np.asarray(event_times, dtype=np.float64)
    events_observed = np.asarray(events_observed, dtype=np.float64)
    eps = float(np.finfo(np.float32).eps)

    t_min = 0. if t_min is None else max(t_min, 0.)
    t_max = float(np.max(event_times)) if t_max is None else min(t_max, float(np.max(event_times)))
    t_min += eps  # corrections for endpoints
    t_max -= eps
    if t_max <= t_min:
        warnings.warn('integrated_brier_score: empty time range, returning NaN.')
        return float('nan')
    times = np.linspace(t_min, t_max, bins)

    kmf = _censoring_km(event_times, events_observed, censor_data)
    scores = np.asarray([brier_score(t, event_times, events_observed, survival_fn, kmf=kmf) for t in times])
    ibs = _trapezoid(scores, times) / (t_max - t_min)

    return float(ibs)


# ---------------------------------------------------------------------------
# C-index
# ---------------------------------------------------------------------------
def concordance_index(tau, times, mu, event_observed=None, censor_data=None, ipcw=True):
    """
    Harrell's C-index truncated at tau, using the patient-specific mu_i as risk score and adjusted for
    censoring by inverse-probability-of-censoring weighting (as described in the paper).

    exp(mu_i) is the predicted median time to event, so a smaller mu means a higher risk.
    A pair (i, j) is comparable if T_i < T_j, T_i < tau and subject i had the event.
    It is concordant if mu_i < mu_j; ties in mu count as 0.5 (Harrell's convention).
    Each comparable pair is weighted by G(T_i)^-2 where G is the Kaplan-Meier estimate of the
    censoring survival function (ipcw=True). With ipcw=False this is the plain truncated Harrell's C.

    :param tau: truncation time (same unit as times, e.g. years)
    :param times: observed times min(T, C)
    :param mu: predicted mu (location of log time); higher = lower risk
    :param event_observed: event indicators (1 = event, 0 = censored)
    :param censor_data: optional (times, events) used to fit the censoring distribution
    :param ipcw: apply inverse probability of censoring weights
    :return: C-index (NaN if there is no comparable pair)
    """
    times = np.asarray(times, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    if event_observed is None:
        event_observed = np.ones_like(times)
    event_observed = np.asarray(event_observed, dtype=np.float64)

    if ipcw:
        kmf = _censoring_km(times, event_observed, censor_data)
        g = kmf.survival_function_at_times(times).values
        with np.errstate(divide='ignore'):
            w = np.where(g > 0, 1. / g ** 2, 0.)
    else:
        w = np.ones_like(times)

    anchors = np.where((event_observed > 0) & (times < tau) & (w > 0))[0]
    concordant = 0.
    total = 0.
    for i in anchors:
        later = times > times[i]
        n_pairs = np.sum(later)
        if n_pairs == 0:
            continue
        mu_j = mu[later]
        concordant += w[i] * (np.sum(mu[i] < mu_j) + 0.5 * np.sum(mu[i] == mu_j))
        total += w[i] * n_pairs

    if total == 0:
        warnings.warn('concordance_index: no comparable pairs before tau=%s, returning NaN.' % tau)
        return float('nan')
    return float(concordant / total)
