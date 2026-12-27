"""Replication of Bayrak & Demir (2018) Examples 1-2, Tables 1-4.

Tables transcribed from the publisher PDF (pdftotext -layout, checked
against word coordinates): in every table x = 0.2 is fixed and the four
rows in each block are t = 0.2, 0.4, 0.6, 0.8.  Columns are
(alpha, beta) = (1,2), (0.75,1.75), (0.5,1.5), (0.25,1.25).
"Consecutive error" Con_{ij} = |u_{i+1,j} - u_{i,j}| is, in the tables,
the magnitude of the single series term added at step (i,j) (with the
(i,j) = (0,0) entry the initial/boundary term itself).

Findings encoded here (see README for discussion):
- Table 1 (Ex1 Case 1/A): reproduced EXACTLY (96/96 to 5-decimal rounding)
  by term_m = [sum_{k=2m}^{9} x^{k-m beta}/Gamma(1+k-m beta)]
              * t^{m alpha}/Gamma(1+m alpha).
  The standard Caputo series for D_x^{m beta} e^x (k from ceil(m beta),
  no upper truncation) matches only 49/96 entries.  The published numbers
  therefore come from a degree-9 truncated e^x polynomial in which each
  RPSM step consumes two powers of x, not from Eq. (43)/(90) as written.
- Table 2 (Ex1 Case 2/B): reproduced by D_t^{m alpha} e^t series with
  k from m, except the final (2,1) row (13 of 80 entries differ, max
  1.93e-4; published values are smaller).  No simple truncation variant
  tried reproduces that row; it is reported as an unresolved discrepancy
  in the published table, not fitted post hoc.
- Tables 3-4 (Ex2): reproduced exactly by the term formulas of
  Eqs. (110)/(79) (verified in code; counts reported in results).
"""
from __future__ import annotations

from math import ceil, exp, gamma

import numpy as np

from . import basis

PARAMS = [(1.0, 2.0), (0.75, 1.75), (0.5, 1.5), (0.25, 1.25)]
TS = [0.2, 0.4, 0.6, 0.8]
X_FIXED = 0.2

# rows: (i, j) -> per t, list over PARAMS
TABLE1 = {
    (0, 0): [[1.22140] * 4 for _ in TS],
    (1, 0): [[0.24428, 0.28213, 0.29148, 0.26963],
             [0.48856, 0.47449, 0.41221, 0.32064],
             [0.73284, 0.64312, 0.50486, 0.35485],
             [0.97712, 0.79799, 0.58296, 0.38131]],
    (2, 0): [[0.02443, 0.03886, 0.04428, 0.03683],
             [0.09771, 0.10992, 0.08856, 0.05209],
             [0.21985, 0.20194, 0.13284, 0.06379],
             [0.39085, 0.31091, 0.17712, 0.07366]],
    (3, 0): [[0.00163, 0.00383, 0.00491, 0.00363],
             [0.01303, 0.01824, 0.01389, 0.00611],
             [0.04397, 0.04542, 0.02552, 0.00829],
             [0.10422, 0.08677, 0.03929, 0.01028]],
    (4, 0): [[0.00008, 0.00029, 0.00043, 0.00028],
             [0.00128, 0.00235, 0.00171, 0.00056],
             [0.00648, 0.00792, 0.00384, 0.00084],
             [0.02048, 0.01877, 0.00683, 0.00112]],
    (5, 0): [[0.0] * 4 for _ in TS],
}

TABLE2 = {
    (0, 0): [[1.46568] * 4, [1.79019] * 4, [2.18654] * 4, [2.67065] * 4],
    (1, 0): [[0.02443, 0.03224, 0.03886, 0.04314],
             [0.02984, 0.04518, 0.06313, 0.08177],
             [0.03644, 0.05906, 0.08909, 0.12533],
             [0.04451, 0.07512, 0.11891, 0.17645]],
    (1, 1): [[0.00163, 0.00234, 0.00311, 0.00383],
             [0.00199, 0.00329, 0.00505, 0.00727],
             [0.00243, 0.00429, 0.00713, 0.01114],
             [0.00297, 0.00546, 0.00951, 0.01568]],
    (2, 0): [[0.00008, 0.00018, 0.00030, 0.00039],
             [0.00010, 0.00029, 0.00066, 0.00121],
             [0.00012, 0.00041, 0.00110, 0.00242],
             [0.00015, 0.00054, 0.00163, 0.00408]],
    (2, 1): [[0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.0, 0.0],
             [0.0, 0.0, 0.00001, 0.0],
             [0.0, 0.0, 0.00001, 0.00004]],
}

TABLE3 = {
    (0, 0): [[1.0] * 4 for _ in TS],
    (1, 0): [[0.04000, 0.06508, 0.10093, 0.14756],
             [0.08000, 0.10945, 0.14273, 0.17548],
             [0.12000, 0.14835, 0.17481, 0.19420],
             [0.16000, 0.18408, 0.20185, 0.20868]],
    (1, 1): [[0.00080, 0.00149, 0.00269, 0.00472],
             [0.00320, 0.00500, 0.00761, 0.01123],
             [0.00720, 0.01017, 0.01398, 0.01864],
             [0.01280, 0.01683, 0.02153, 0.02671]],
    (1, 2): [[0.00266, 0.00539, 0.01072, 0.02090],
             [0.02125, 0.03624, 0.06065, 0.09943],
             [0.07171, 0.11053, 0.16714, 0.24758],
             [0.16998, 0.24382, 0.34311, 0.47296]],
    (2, 1): [[0.00267, 0.00794, 0.02019, 0.04379],
             [0.02133, 0.04493, 0.08074, 0.12385],
             [0.07200, 0.12381, 0.18167, 0.22753],
             [0.17067, 0.25416, 0.32296, 0.35031]],
}

TABLE4 = {
    (0, 0): [[1.04000] * 4, [1.08000] * 4, [1.12000] * 4, [1.16000] * 4],
    (1, 0): [[0.00080, 0.00149, 0.00269, 0.00472],
             [0.00320, 0.00595, 0.01077, 0.01889],
             [0.00720, 0.01339, 0.02422, 0.04250],
             [0.01280, 0.02380, 0.04306, 0.07555]],
    (1, 1): [[0.00001, 0.00069, 0.00262, 0.00699],
             [0.00009, 0.00016, 0.00120, 0.00408],
             [0.00029, 0.00051, 0.00048, 0.00044],
             [0.00068, 0.00150, 0.00281, 0.00454]],
    (1, 2): [[0.00003, 0.00006, 0.00012, 0.00026],
             [0.00005, 0.00011, 0.00024, 0.00050],
             [0.00007, 0.00015, 0.00033, 0.00069],
             [0.00008, 0.00017, 0.00037, 0.00077]],
    (2, 0): [[0.00003, 0.00007, 0.00018, 0.00040],
             [0.00005, 0.00017, 0.00051, 0.00135],
             [0.00008, 0.00029, 0.00093, 0.00274],
             [0.00011, 0.00041, 0.00144, 0.00453]],
}


def table1_term(m, alpha, beta, x=X_FIXED, t=0.8, convention="published",
                kmax=9):
    if convention == "caputo":
        kmax = 60
    return float(abs(basis.ex1_term(x, t, m, alpha, beta, kmax=kmax,
                                     convention=convention)))


def _Dt_exp_series(t, order, lo, kmax=40):
    return sum(t ** (k - order) / gamma(1 + k - order)
               for k in range(lo, kmax + 1))


def table2_term(i, j, alpha, beta, x=X_FIXED, t=0.8):
    if (i, j) == (0, 0):
        return exp(t) * (1.0 + x)
    # coefficient D_t^{i alpha} e^t, series k from i (published convention)
    coeff = _Dt_exp_series(t, i * alpha, lo=i)
    return abs(coeff * x ** (i * beta + j) / gamma(1 + i * beta + j))


def table3_term(i, j, alpha, beta, x=X_FIXED, t=0.8):
    if (i, j) == (0, 0):
        return 1.0
    terms = {(1, 0): 0, (1, 1): 1, (1, 2): 2, (2, 1): 3}
    term = basis.ex2_terms(alpha, beta)[terms[(i, j)]]
    return float(abs(term["a"](np.array([x]))[0] * t ** term["e"]
                     / gamma(1 + term["e"])))


def table4_term(i, j, alpha, beta, x=X_FIXED, t=0.8):
    if (i, j) == (0, 0):
        return 1.0 + t * x
    if (i, j) == (1, 0):   # [D_t^alpha 1 - f(0,t)] x^beta/Gamma(1+beta)
        coeff = t ** 2
        return abs(coeff * x ** beta / gamma(1 + beta))
    if (i, j) == (1, 1):   # [D_t^alpha t - f_x(0,t)] x^{1+beta}/Gamma(2+beta)
        coeff = t ** (1 - alpha) / gamma(2 - alpha) - (1 - t ** 3)
        return abs(coeff * x ** (1 + beta) / gamma(2 + beta))
    if (i, j) == (1, 2):   # [-f_xx(0,t)] x^{2+beta}/Gamma(3+beta)
        coeff = -(2 * t - t ** 4)
        return abs(coeff * x ** (2 + beta) / gamma(3 + beta))
    if (i, j) == (2, 0):   # [D_t^{2alpha} 1 - D_t^alpha f(0,t)] x^{2beta}/...
        coeff = 2.0 * t ** (2 - alpha) / gamma(3 - alpha)
        return abs(coeff * x ** (2 * beta) / gamma(1 + 2 * beta))
    raise KeyError((i, j))


def compare_table(table, term_fn, **kw):
    rows = []
    for (i, j), per_t in table.items():
        for ti, t in enumerate(TS):
            for pi, (alpha, beta) in enumerate(PARAMS):
                published = per_t[ti][pi]
                ours = term_fn(i, j, alpha, beta, t=t, **kw) \
                    if term_fn is not table1_term else \
                    term_fn(i, alpha, beta, t=t, **kw)
                rows.append(dict(i=i, j=j, x=X_FIXED, t=t, alpha=alpha,
                                 beta=beta, published=published, ours=ours,
                                 abs_diff=abs(ours - published),
                                 match_rounding=bool(
                                     abs(ours - published) <= 5.1e-6)))
    n_match = sum(r["match_rounding"] for r in rows)
    return dict(n_entries=len(rows), n_match_rounding=n_match,
                max_abs_diff=max(r["abs_diff"] for r in rows), rows=rows)
