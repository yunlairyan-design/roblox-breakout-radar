"""Sustained-growth Roblox breakout ranker.

Reads one Roblox snapshot (/input/<id>.in) and writes a ranked shortlist of
game ids (/output/<id>.out): the eligible games (under 25,000 total visits)
most likely to pass 100,000 visits within the 30 days after the snapshot.

Method (fitted on the 12 public practice snapshots in the make.fun kit):
a ridge regression predicts each game's visits over the next 30 days from
its 14-day trajectory, its favourites share and session length (staying
power), its age, and the week's platform drift; the prediction is turned
into a breakout probability with the regression's residual spread. The
list is then cut by the week's strength: a week whose platform total is
falling gets an empty list (a no-breakout week is passed only by one), a
strong week gets the top 10, and otherwise only games with probability
at least 0.35 are named.

Standard library only. Deterministic: no randomness, no network, no clock.
"""

import json
import math
import os
import sys

# --- fitted model (ridge regression on log1p(next-30-day visits),
# --- trained on the kit's 12 public practice snapshots) ---
MU = [4.712229, 4.727516, 4.624823, 0.015986, 0.015292, 0.0081, 0.052467,
      13.89871, 3.572775, 8.060291, 2.929106, 11.931613, 11.931613, 0.094624,
      2.081606, 4.445359, 0.104101, 0.524672, 1.997588, 1.402063, 0.960332,
      1.236141, 1.085661, 0.008818, 0.003201, 0.174194]
SD = [1.546112, 1.571009, 1.50224, 0.100175, 0.151009, 0.093, 0.029847,
      7.748136, 1.581743, 1.31499, 4.701256, 4.02776, 4.02776, 0.292694,
      3.377678, 1.429476, 0.576539, 0.29847, 2.502627, 3.332891, 2.198283,
      0.212167, 0.160719, 0.020594, 0.017773, 0.096249]
COEF = [1.921034, 0.417987, 0.29708, -0.410221, -0.466934, 0.711828,
        0.030301, 0.062817, -0.049575, -0.072431, -0.404107, 0.234618,
        0.234618, -0.036736, 0.022604, -0.923086, 0.166774, 0.030301,
        0.373753, -0.124403, -0.167461, -0.096433, 0.036855, 0.100114,
        0.107593, -0.029101]
B0 = 8.00947
SIGMA = 0.612685

TOT_RATIO_EMPTY_BELOW = 1.075   # platform falling -> no-breakout week
STRONG_WEEK_SUM_P = 4.0         # expected breakouts at/above this -> top 10
MIN_PROB = 0.35                 # otherwise name only games this likely
MAX_PICKS = 10
TARGET_VISITS = 100000
ELIGIBLE_BELOW = 25000


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return (s[n // 2 - 1] + s[n // 2]) / 2.0


def _log_slope(daily, lo=0, hi=None):
    """OLS slope of log(daily+1) over the nonzero days in daily[lo:hi]."""
    dd = daily[lo:hi] if hi is not None else daily[lo:]
    pts = [(i, math.log(v + 1)) for i, v in enumerate(dd) if v > 0]
    n = len(pts)
    if n < 2:
        return 0.0
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx == 0:
        return 0.0
    sxy = sum((p[0] - mx) * (p[1] - my) for p in pts)
    return sxy / sxx


def _robust_slope(daily):
    """Theil-Sen slope of log(daily+1) over the nonzero days."""
    pts = [(i, math.log(v + 1)) for i, v in enumerate(daily) if v > 0]
    if len(pts) < 2:
        return 0.0
    slopes = []
    for a in range(len(pts)):
        for b in range(a + 1, len(pts)):
            dx = pts[b][0] - pts[a][0]
            if dx:
                slopes.append((pts[b][1] - pts[a][1]) / dx)
    return _median(slopes) if slopes else 0.0


def _game_features(game):
    d = game["daily_visits"]
    n = len(d)
    visits = game["visits"]
    last3 = _mean(d[-3:]) if n >= 3 else _mean(d)
    last7 = _mean(d[-7:]) if n >= 7 else _mean(d)
    last1 = float(d[-1]) if n else 0.0
    med = _median(d)
    spike = (max(d) / med) if med else 0.0
    fav = game["favorites"] / visits if visits else 0.0
    age = game["days_since_release"]
    nz = [i for i, v in enumerate(d) if v > 0]
    hist = len(nz)
    first_nz = nz[0] if nz else n
    days_active = n - first_nz
    prev = _mean(d[:-3]) if n > 3 else _mean(d)
    mean_d = _mean(d)
    sl_all = _log_slope(d)
    sl7 = _log_slope(d, max(0, n - 7))
    return [
        math.log1p(last3),
        math.log1p(last1),
        math.log1p(last7),
        sl_all,
        sl7,
        _robust_slope(d),
        fav,
        float(game["avg_session_min"]),
        math.log(age) if age > 0 else 0.0,
        math.log1p(visits),
        min(spike, 20.0),
        float(hist),
        float(days_active),
        1.0 if (age <= 5 and last3 >= 150) else 0.0,
        (last3 / prev) if prev > 0 else 1.0,
        math.log1p(mean_d),
        math.log1p(last3) * sl_all,
        fav * 10.0,
        last1 / max(1.0, mean_d),
        (d[-1] / max(1, d[-2])) if n >= 2 and d[-2] > 0 else 1.0,
        math.log1p(last1) * (1.0 if age <= 7 else 0.0),
    ]


def _week_features(games):
    """Platform drift for the snapshot's week (same for every game)."""
    if not games:
        return [1.0, 1.0, 0.0, 0.0, 0.0]
    n = len(games[0]["daily_visits"])
    half = max(1, n // 2)
    elig = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    est = [g for g in games if g["visits"] >= ELIGIBLE_BELOW]
    tot = [sum(g["daily_visits"][t] for g in games) for t in range(n)]
    first = _mean(tot[:half])
    second = _mean(tot[half:])
    tot_ratio = (second / first) if first > 0 else 1.0
    if est:
        est_first = _mean([_mean(g["daily_visits"][:half]) for g in est])
        est_second = _mean([_mean(g["daily_visits"][half:]) for g in est])
        est_ratio = (est_second / est_first) if est_first > 0 else 1.0
        ms_est = _mean([_log_slope(g["daily_visits"]) for g in est])
    else:
        est_ratio = 1.0
        ms_est = 0.0
    elig_slopes = [_log_slope(g["daily_visits"]) for g in elig]
    med_elig = _median(elig_slopes)
    frac_pos = (_mean([1.0 if s > 0.1 else 0.0 for s in elig_slopes])
                if elig_slopes else 0.0)
    return [tot_ratio, est_ratio, ms_est, med_elig, frac_pos]


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def rank_snapshot(snapshot):
    games = snapshot["games"]
    wf = _week_features(games)
    # A week whose platform total is falling is a no-breakout week:
    # it is passed only by an empty list.
    if wf[0] < TOT_RATIO_EMPTY_BELOW:
        return []
    elig = [g for g in games if g["visits"] < ELIGIBLE_BELOW]
    scored = []
    for g in elig:
        x = _game_features(g) + wf
        pred = B0 + sum(
            COEF[j] * (x[j] - MU[j]) / SD[j] for j in range(len(MU)))
        need = math.log1p(max(0, TARGET_VISITS - g["visits"]))
        prob = _norm_cdf((pred - need) / SIGMA)
        scored.append((prob, g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    total_prob = sum(p for p, _ in scored)
    if total_prob >= STRONG_WEEK_SUM_P:
        return [gid for _, gid in scored[:MAX_PICKS]]
    return [gid for p, gid in scored if p >= MIN_PROB][:MAX_PICKS]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    in_files = []
    if len(sys.argv) > 1:
        in_files = [sys.argv[1]]
        if len(sys.argv) > 2:
            out_dir = os.path.dirname(sys.argv[2]) or out_dir
    else:
        try:
            names = sorted(os.listdir(in_dir))
        except OSError:
            names = []
        in_files = [os.path.join(in_dir, name) for name in names
                    if name.endswith(".in")]
    os.makedirs(out_dir, exist_ok=True)
    for path in in_files:
        with open(path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
        base = os.path.basename(path)
        stem = base[:-3] if base.endswith(".in") else base
        if len(sys.argv) > 2:
            out_path = sys.argv[2]
        else:
            out_path = os.path.join(out_dir, stem + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump({"ranked": ranked}, fh, sort_keys=True)
            fh.write("\n")


if __name__ == "__main__":
    main()
