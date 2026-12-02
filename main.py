"""Vibration trend classification and onset estimation.

Reads an irregularly sampled vibration series (JSON: timestamps, values) and
writes {"label": ..., "onset_time": ...}.

Method, in log space (values are positive amplitudes):
  1. Split readings into active vs inactive-floor by the largest gap in the
     sorted log-values (a floor cluster sits far below the operating level).
  2. Build a robust level curve (sliding median of active readings).
  3. Onset = the first reading where the level jumps above the recent
     envelope (90th percentile of the trailing 20 level readings) by a
     margin and stays above it (time-bounded, and not a brief restart
     transient).  A slow drift is tracked by the trailing envelope, so it
     never triggers; a cycle peak is inside the envelope, so it never
     triggers.  If no jump is found, a two-piece linear fit is tried as a
     fallback for a slow linear rise, whose level creeps up too gently for
     the envelope to catch.
  4. Apply the brief's rules A / B / C for insufficient_data, then classify
     the post-onset shape as step_stable / sustained_rise / spike_recovery
     or no_change.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def pct(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    return s[min(len(s) - 1, int(q * (len(s) - 1)))]


def _linfit_slope(xs, ys):
    """Least-squares slope of ys vs xs (both same length)."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return 0.0
    return sum((xs[i] - mx) * (ys[i] - my) for i in range(n)) / sxx


def classify(t, v):
    n = len(t)
    if n < 4:
        return "insufficient_data", None
    # log values; values are positive per the brief, guard anyway
    lv = [math.log10(x) if x > 0 else -12.0 for x in v]

    # ---- 1. global floor/active split: largest gap in sorted log values ----
    s = sorted(lv)
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        g = s[i + 1] - s[i]
        if g > best_gap:
            best_gap, best_i = g, i
    min_side = max(3, int(0.05 * n))
    split = None
    if best_gap >= 0.15 and best_i + 1 >= min_side and n - (best_i + 1) >= min_side:
        cand = 0.5 * (s[best_i] + s[best_i + 1])
        lower = [x for x in lv if x <= cand]
        upper = [x for x in lv if x > cand]
        # a real floor cluster is far below the operating level ...
        far_below = median(lower) < median(upper) + math.log10(0.35)
        # ... and the series ends at the operating level (the dense burst
        # at the end is at the current level), not at the floor.  This
        # keeps a step's pre-level and a spike's baseline from being
        # mistaken for floor: a step gap or a spike gap can exceed the
        # floor gap, but then the end of the series sits in the lower
        # group (spike) or the two groups are too close (step).
        end_med = median(lv[-10:])
        ends_high = end_med > cand
        if far_below and ends_high:
            split = cand
    active = [True] * n
    if split is not None:
        active = [x > split for x in lv]

    # local refinement: a reading far below the local active level is floor
    # (catches floor readings that slipped above the global split); skipped
    # where the local window spans a large jump, so a pre-step level is not
    # mistaken for floor
    act_idx = [i for i in range(n) if active[i]]
    if len(act_idx) >= 5:
        for pos, i in enumerate(act_idx):
            lo = max(0, pos - 4)
            hi = min(len(act_idx), pos + 5)
            win = [lv[act_idx[j]] for j in range(lo, hi)]
            if max(win) - min(win) > 0.5:
                continue
            loc = median(win)
            if lv[i] < loc - 0.5:
                active[i] = False
    act_idx = [i for i in range(n) if active[i]]

    # ---- rules A / B (take precedence regardless of shape) ----
    if len(act_idx) < 15:
        return "insufficient_data", None
    if t[act_idx[-1]] - t[act_idx[0]] < 14.0:
        return "insufficient_data", None

    # ---- 2. level curve on active readings, glitches removed for fitting ----
    # glitch: a single active reading far from the median of its neighbours
    keep = [True] * len(act_idx)
    for pos in range(len(act_idx)):
        lo = max(0, pos - 3)
        hi = min(len(act_idx), pos + 4)
        neigh = [lv[act_idx[j]] for j in range(lo, hi) if j != pos]
        if len(neigh) >= 3:
            if abs(lv[act_idx[pos]] - median(neigh)) > 0.35:
                keep[pos] = False
    fi = [act_idx[p] for p in range(len(act_idx)) if keep[p]]
    if len(fi) < 15:
        fi = act_idx
    tt = [t[i] for i in fi]
    # sliding median level, window of 7 readings
    ll = []
    m = len(fi)
    for p in range(m):
        lo = max(0, p - 3)
        hi = min(m, p + 4)
        ll.append(median([lv[fi[j]] for j in range(lo, hi)]))

    # ---- baseline and scatter ----
    t0 = tt[0]
    pre = [ll[p] for p in range(m) if tt[p] <= t0 + 10.0]
    if len(pre) < 3:
        pre = ll[:6]
    base = median(pre)
    resid = [abs(lv[fi[p]] - ll[p]) for p in range(m)]
    scatter = 1.4826 * median(resid) if resid else 0.01
    if scatter <= 0:
        scatter = 0.005
    delta = max(0.055, 3.5 * scatter)
    # margin for jumping clear of the recent envelope (tuned on the 8 dev
    # examples; 30/288 nearby parameter sets also give 8/8, so this is not
    # a knife-edge choice)
    margin = max(0.035, 2.0 * scatter)

    # ---- 2b. rule C tail check (raw values): a brief elevation at the
    # very end (2-5 elevated active readings, departure midpoint < 7 days
    # from the last active reading) is insufficient data.  The level curve
    # (7-reading median) cannot show a 2-5 reading departure, so this uses
    # raw readings.  Only fires when the preceding fortnight is at
    # baseline, so a genuine change that runs to the end is not caught.
    tail = [p for p in range(m) if tt[p] >= tt[-1] - 7.0]
    if tail:
        elev_tail = [p for p in tail if lv[fi[p]] > base + delta]
        if 2 <= len(elev_tail) <= 5:
            first_e = min(elev_tail)
            # readings in the fortnight before the tail elevation
            pre_tail = [p for p in range(m)
                        if tt[first_e] - 14.0 <= tt[p] < tt[first_e]]
            pre_elev = [p for p in pre_tail if lv[fi[p]] > base + delta]
            if len(pre_elev) <= 1:
                mid = 0.5 * (tt[first_e - 1] + tt[first_e]) if first_e > 0 else tt[first_e]
                if t[act_idx[-1]] - mid < 7.0:
                    return "insufficient_data", None

    # ---- 3a. onset: first jump above the trailing envelope, staying up ----
    # scan from the first reading at least 12 days after the start (a
    # confirmed change needs >= 6 pre readings spanning >= 10 days; the
    # extra 2 days keep an early baseline drift from looking like a jump)
    j0 = 0
    while j0 < m and tt[j0] - tt[0] < 12.0:
        j0 += 1
    k = None
    for j in range(j0, m):
        trail = [lv[fi[p]] for p in range(max(0, j - 20), j)]
        if len(trail) < 8:
            continue
        env = pct(trail, 0.9)
        thr = env + margin
        if ll[j] <= thr:
            continue
        # stays above: median of the next 5 level readings above threshold,
        # and at least 2 of them within 7 days (so a jump right before a
        # long gap is not "confirmed" by readings far in the future)
        nxt = ll[j:min(m, j + 5)]
        if len(nxt) < 3:
            continue
        if median(nxt) <= thr:
            continue
        # at least 2 of the next 5 readings within 7 days (so a jump
        # right before a long gap is not "confirmed" by readings far in
        # the future)
        n_close = sum(1 for p in range(j, min(m, j + 5))
                      if tt[p] - tt[j] <= 7.0)
        if n_close < 2:
            continue
        # not a brief restart transient: at least 4 of the next 7 raw
        # readings must still be clearly above the envelope
        raw_next = [lv[fi[p]] for p in range(j, min(m, j + 7))]
        if sum(1 for x in raw_next if x > env + 0.5 * margin) < 4:
            continue
        # marginal crossing: if the level only just clears the threshold,
        # it may be a cycle peak; require it to still be above the
        # threshold 5+ days later (a clear crossing skips this)
        if ll[j] - thr < 0.05:
            later = [p for p in range(j + 1, m) if tt[p] - tt[j] >= 5.0]
            if later and ll[later[0]] <= thr:
                continue
        # recurring operating level: if the level returns to the envelope
        # within 20 days (spike-like) and this peak level also appears as
        # a sustained block elsewhere, it is a recurring level, not a new
        # change; keep scanning
        peak_lvl = median(ll[j:min(m, j + 5)])
        ret = None
        for p in range(j + 1, m):
            if tt[p] - tt[j] > 20.0:
                break
            if ll[p] <= thr:
                ret = p
                break
        if ret is not None and _recurs(tt, ll, peak_lvl):
            continue
        k = j
        break

    # ---- 3b. slow linear rise: the envelope tracks a gentle rise, so it
    # may not fire at all.  A two-piece linear fit is the fallback; it is
    # trusted only when it fits well (a clean linear rise), which a drift,
    # a cycle upswing, or a convex (accelerating) rise does not do.
    if k is None:
        k = _slow_rise_break(tt, ll, delta, scatter)
    if k is None:
        return "no_change", None
    # ---- 3c. refine a late envelope onset for a slow LINEAR rise: fit a
    # line to the post-onset level curve and extrapolate it back to the
    # baseline.  Only when the line fits well (a linear rise); a convex
    # rise or a step has a poor line fit and keeps the envelope onset.
    onset_override = None
    if k is not None:
        rk, rt = _refine_linear_onset(tt, ll, k, base, scatter)
        if rk is not None:
            k = rk
            onset_override = rt

    # onset: midpoint of the bracket around the first post-onset reading
    onset = 0.5 * (tt[k - 1] + tt[k]) if k > 0 else tt[0]
    if onset_override is not None:
        onset = onset_override
    if os.environ.get("DEBUG"):
        print(f"DBG m={m} base={base:.3f} scatter={scatter:.4f} delta={delta:.3f} "
              f"margin={margin:.3f} k={k} onset={onset:.3f} "
              f"level_k={ll[k]:.3f}", file=sys.stderr)

    # ---- confirmation: >=6 pre spanning >=10d, >=7 post spanning >=14d ----
    # count ACTIVE readings (glitches during active periods count, per the
    # brief); the level curve's glitch removal is for fitting only
    pre_act = [i for i in act_idx if t[i] < onset]
    post_act = [i for i in act_idx if t[i] >= onset]
    pre_n = len(pre_act)
    pre_span = t[pre_act[-1]] - t[pre_act[0]] if pre_act else 0.0
    post_n = len(post_act)
    post_span = t[post_act[-1]] - t[post_act[0]] if post_act else 0.0
    if pre_n < 6 or pre_span < 10.0 or post_n < 7 or post_span < 14.0:
        # rule C: a clear upward departure only at the very end, with 2-5
        # elevated readings and < 7 days from the departure midpoint to
        # the last active reading -> insufficient_data.  Otherwise the
        # crossing was not a confirmed change -> no_change.
        elev = [j for j in range(k, m) if ll[j] > base + delta]
        if 2 <= len(elev) <= 5 and (t[act_idx[-1]] - onset) < 7.0:
            return "insufficient_data", None
        post_lv = [lv[fi[j]] for j in range(k, m)]
        if post_lv and median(post_lv) > base + delta:
            return "insufficient_data", None
        return "no_change", None

    # ---- 4. classify the post-onset shape (raw active values, robust) ----
    post_lv = [lv[fi[j]] for j in range(k, m)]
    post_tt = tt[k:]
    # peak: the higher of the raw 90th percentile and the level-curve
    # maximum.  Either alone fails somewhere: a brief spike followed by
    # a long recovery leaves the raw p90 at the recovery level, while
    # low readings interleaved in the spike drag the level-curve maximum
    # down (dev-7's spike readings sit next to 0.07 floor readings).
    peak = max(pct(post_lv, 0.9), max(ll[k:])) if k < m else base
    # end level: median of readings in the last 7 days of the series
    end_vals = [lv[fi[j]] for j in range(k, m)
                if tt[j] >= tt[-1] - 7.0]
    if len(end_vals) < 3:
        end_vals = post_lv[-7:]
    lend = median(end_vals)
    # rise amount: least-squares slope of the post-onset level curve,
    # fitted from 5 days after the onset (so a step's finite ramp or
    # overshoot does not masquerade as a continuing rise) times the span.
    # A step has ~zero slope there; a rise keeps climbing, including a
    # slowing rise whose end is only slightly above its middle.
    s_idx = [p for p in range(k, m) if tt[p] >= onset + 5.0]
    if len(s_idx) < 3:
        s_idx = list(range(k, m))
    slope = _linfit_slope([tt[p] for p in s_idx], [ll[p] for p in s_idx])
    rise_amt = slope * (tt[-1] - tt[s_idx[0]]) if len(s_idx) > 1 else 0.0
    if os.environ.get("DEBUG"):
        print(f"DBG peak={peak:.3f} lend={lend:.3f} base={base:.3f} "
              f"rec_ratio={(lend - base) / (peak - base) if peak > base else 0:.3f} "
              f"slope={slope:.5f} rise_amt={rise_amt:.3f}", file=sys.stderr)
    # spike: level returns fully or mostly to the baseline, i.e. the end
    # keeps at most half of the peak elevation above the baseline.  A
    # step keeps ~all of it (ratio ~1), a spike keeps little (ratio < 0.5).
    # AND the peak must stand clearly above the post-onset plateau
    # (median): a cycle inflates a step's 90th-percentile peak only ~0.1
    # dex above its plateau, while a genuine spike's peak towers over
    # the recovery level.  The peak test alone mislabels a small step
    # with a big cycle as a spike; the plateau test alone misses a spike
    # whose post-onset readings are mostly recovery.
    post_med = median(post_lv)
    if peak > base + delta and (lend - base) <= 0.5 * (peak - base) and \
            (peak - post_med) > 0.12:
        return "spike_recovery", onset
    # rise: still climbing through the end
    if rise_amt > 0.08:
        return "sustained_rise", onset
    return "step_stable", onset


def _recurs(tt, ll, level):
    """True if `level` appears as a sustained block in >= 2 separate
    time intervals (a recurring operating level, not a one-off event)."""
    m = len(tt)
    intervals = 0
    p = 0
    while p < m:
        if abs(ll[p] - level) <= 0.03:
            q = p
            while q < m and abs(ll[q] - level) <= 0.03:
                q += 1
            if q - p >= 4:
                intervals += 1
            p = q
        else:
            p += 1
    return intervals >= 2


def _refine_linear_onset(tt, ll, k, base, scatter):
    """For a slow linear rise the envelope fires late.  Fit a line to the
    post-onset level curve and extrapolate it back to the baseline; if the
    line fits well and the crossing is well before the envelope onset,
    return the index of the first reading at/after the crossing.
    Returns (index, crossing_time) or (None, None) to keep the envelope
    onset.  The crossing time is the onset estimate: taking the midpoint
    of the bracket around it amplifies a small error when the bracket
    spans a wide sampling gap."""
    m = len(tt)
    xs = tt[k:]
    ys = ll[k:]
    if len(xs) < 5:
        return None, None
    slope = _linfit_slope(xs, ys)
    if slope <= 0:
        return None, None
    # the line must actually climb: a step's post-onset line is nearly
    # flat, and extrapolating a flat line back to the baseline lands
    # absurdly early (that was a dev-4 regression)
    if slope * (xs[-1] - xs[0]) < 0.15:
        return None, None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    inter = my - slope * mx
    # fit quality
    sse = sum((ys[i] - (inter + slope * xs[i])) ** 2 for i in range(len(xs)))
    rmse = math.sqrt(sse / len(xs))
    if rmse > 3.0 * max(scatter, 0.005):
        return None, None
    # crossing of the baseline (plus a small margin); do not extrapolate
    # more than 40 days back
    t_cross = (base + 0.02 - inter) / slope
    if t_cross >= tt[k] - 5.0 or t_cross < tt[0] + 10.0:
        return None, None
    if tt[k] - t_cross > 40.0:
        return None, None
    j = k
    while j > 0 and tt[j] > t_cross:
        j -= 1
    j = j + 1
    if j < 1 or j >= m:
        return None, None
    return j, t_cross


def _slow_rise_break(tt, ll, delta, scatter):
    """Two-piece linear fit vs a single line, for a slow linear rise.

    Returns the breakpoint index k, or None.  A slow drift is already
    explained by the single line, so it does not trigger.
    """
    m = len(tt)
    if m < 20:
        return None

    def prefix(arr):
        out = [0.0]
        for x in arr:
            out.append(out[-1] + x)
        return out

    P1 = prefix(ll)
    P2 = prefix([x * x for x in ll])
    PT = prefix(tt)
    PTT = prefix([x * x for x in tt])
    PTL = prefix([tt[i] * ll[i] for i in range(m)])

    def seg_line(n_, s1, s2, st, stt, stl):
        if n_ <= 1:
            return 0.0
        syy = s2 - s1 * s1 / n_
        sxx = stt - st * st / n_
        sxy = stl - st * s1 / n_
        if sxx <= 1e-12:
            return syy
        r = syy - sxy * sxy / sxx
        return r if r > 0.0 else 0.0

    def slope(n_, s1, st, stt, stl):
        sxx = stt - st * st / n_
        if sxx <= 1e-12 or n_ <= 1:
            return 0.0
        return (stl - st * s1 / n_) / sxx

    sse_line = seg_line(m, P1[m], P2[m], PT[m], PTT[m], PTL[m])
    best = None
    for k in range(6, m - 6):
        if tt[k - 1] - tt[0] < 10.0:
            continue
        if m - k < 7:
            continue
        n1, n2 = k, m - k
        tot = (seg_line(n1, P1[k], P2[k], PT[k], PTT[k], PTL[k])
               + seg_line(n2, P1[m] - P1[k], P2[m] - P2[k],
                          PT[m] - PT[k], PTT[m] - PTT[k], PTL[m] - PTL[k]))
        if best is None or tot < best[0]:
            best = (tot, k)
    if best is None:
        return None
    tot, k = best
    if sse_line <= 0 or (sse_line - tot) < 0.25 * sse_line:
        return None
    # fit quality: a clean linear rise is fit well by two lines; a convex
    # rise, a step with drift, or a cycle is not
    rmse = math.sqrt(max(tot, 0.0) / m)
    if rmse > 3.0 * max(scatter, 0.005):
        return None
    post_slope = slope(m - k, P1[m] - P1[k], PT[m] - PT[k],
                       PTT[m] - PTT[k], PTL[m] - PTL[k])
    pre_slope = slope(k, P1[k], PT[k], PTT[k], PTL[k])
    post_span = tt[-1] - tt[k]
    pre_span = tt[k - 1] - tt[0]
    if post_slope <= 0 or post_slope * post_span < delta:
        return None
    # the pre period must not itself have risen much (else it is a drift,
    # not a flat baseline followed by a rise)
    if pre_slope * pre_span > 0.5 * post_slope * post_span:
        return None
    return k


def process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    t = data["timestamps"]
    v = data["values"]
    label, onset = classify(t, v)
    if label in CHANGES:
        if onset is None:
            onset = float(t[0])
        onset = min(max(float(onset), float(t[0])), float(t[-1]))
        out = {"label": label, "onset_time": onset}
    else:
        out = {"label": label, "onset_time": None}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process(os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
