"""Is it a property of the calibration error, and no slip of the code, that its resampling interval leans upwards?

Invented probabilities that are exactly right by construction: the label of every text is drawn with its own
probability. Written with numpy alone, apart from the evaluation code, as a cross-check of it.

Usage: python3 check_calibration_error_resampling.py      (about a minute; prints one line per number of texts)
Output on 21 Nov 2026 (numpy 2.5.3):
    n = 48:  mean estimate 0.126, mean of the resampled values 0.162, estimate below its own interval in 6% of the worlds
    n = 280: mean estimate 0.051, mean of the resampled values 0.072, estimate below its own interval in 13%
    n = 560: mean estimate 0.036, mean of the resampled values 0.052, estimate below its own interval in 18%
"""
import numpy as np


def ece(y, p, bins=10):
    order = np.argsort(p, kind="stable")
    groups = np.array_split(order, bins)                       # groups of equal size
    return sum(abs(y[g].mean() - p[g].mean()) * len(g) for g in groups) / len(p)


rng = np.random.default_rng(0)
for n in (48, 280, 560):
    below, inside, est_all, rep_mean, basic_inside = 0, 0, [], [], 0
    worlds = 300
    for _ in range(worlds):
        p = rng.beta(0.6, 0.6, n)                              # many confident predictions, as a detector gives
        y = (rng.random(n) < p).astype(float)
        est = ece(y, p)
        reps = np.array([ece(y[i], p[i]) for i in rng.integers(0, n, size=(400, n))])
        lo, hi = np.quantile(reps, [0.025, 0.975])
        below += est < lo
        inside += lo <= est <= hi
        basic_inside += max(0.0, 2 * est - hi) <= 0.0          # the true error is 0: does the shifted interval reach it?
        est_all.append(est)
        rep_mean.append(reps.mean())
    print(f"n = {n}: true error 0 | mean estimate {np.mean(est_all):.3f} | mean of the resampled values {np.mean(rep_mean):.3f} | "
          f"estimate below its own interval in {below / worlds:.0%} of the worlds | "
          f"shifted interval reaches 0 in {basic_inside / worlds:.0%}")
