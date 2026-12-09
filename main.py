"""Exact 0/1 knapsack solver for make.fun "0/1 Knapsack Blitz".

Reads the batch from /input/<id>.in, writes answers to /output/<id>.out.
Python 3.13, standard library only, no network.

Method, per case (all exact):
  * drop items heavier than W and value-0 items (they never change the answer)
  * if every usable item fits, the answer is the sum of values
  * weight-class dominance: of items sharing a weight w, only the
    floor(W/w) most valuable can ever be taken
  * otherwise pick the cheapest exact method by estimated cost:
      - packed SWAR DP over capacities (values packed into one big int,
        one big-int step per item does all capacities at once)
      - packed SWAR DP over values (min weight per value, same trick)
      - meet in the middle (n <= 40)
      - Pareto-frontier (best weight/value pairs) as a fallback
"""

import os
from bisect import bisect_right

_INF = 10 ** 30


# ---------------------------------------------------------------- SWAR helpers

def _swar_cap(items, W, total_value):
    """Max value with weight <= W.  dp[w] = best value with weight <= w,
    packed one field per capacity into a single int (field width B bits,
    top bit of each field kept clear as a guard for the SWAR max)."""
    B = total_value.bit_length() + 1
    width = (W + 1) * B
    MASK = (1 << width) - 1
    REP = MASK // ((1 << B) - 1)          # every field == 1
    H = REP << (B - 1)                    # guard bit of every field
    NOTH = MASK ^ H
    dp = 0
    repw = {}
    for w, v in items:
        sh = w * B
        rw = repw.get(w)
        if rw is None:
            rw = (REP << sh) & MASK       # 1s in fields w..W
            repw[w] = rw
        # cand[field i] = dp[i-w] + v for i >= w, else 0
        cand = ((dp << sh) + v * rw) & MASK
        # dp = elementwise max(dp, cand), guard-bit SWAR compare
        d = (dp | H) - (cand & NOTH)
        m = (d & H) >> (B - 1)            # 1 bit per field where dp >= cand
        sel = (m << B) - m                # whole field set where dp wins
        dp = (dp & sel) | (cand & ~sel)
    return (dp >> (W * B)) & ((1 << B) - 1)


def _swar_val(items, W, total_value, total_weight, max_w):
    """Max value with weight <= W via min-weight-per-value DP.
    dp[v] = min weight achieving exactly value v (INF if impossible)."""
    B = (total_weight + max_w).bit_length() + 1
    width = (total_value + 1) * B
    MASK = (1 << width) - 1
    REP = MASK // ((1 << B) - 1)
    H = REP << (B - 1)
    NOTH = MASK ^ H
    INF = (1 << (B - 1)) - 1 - max_w       # INF + any weight stays < 2**(B-1)
    INF_ALL = INF * REP                     # INF in every field
    dp = INF * (REP - 1)                  # field 0 = 0, the rest INF
    repw = {}
    for w, v in items:
        sh = v * B
        ent = repw.get(v)
        if ent is None:
            # rw: 1s in fields v..V; lowinf: INF in fields below v (the
            # shift leaves 0s there, and 0 would win a min wrongly)
            ent = ((REP << sh) & MASK, INF_ALL & ((1 << sh) - 1))
            repw[v] = ent
        rw, lowinf = ent
        cand = (((dp << sh) + w * rw) | lowinf) & MASK
        # dp = elementwise min(dp, cand)
        d = (dp | H) - (cand & NOTH)
        m = (d & H) >> (B - 1)            # 1 bit per field where dp >= cand
        sel = (m << B) - m
        dp = (cand & sel) | (dp & ~sel)
    # largest v whose min weight is <= W: bad has one bit per field at
    # position i*B where dp[i] > W; keep those positions, take the top one.
    # Compare against min(W, total_weight): if W >= total_weight every
    # value is reachable (all fit), and the cap keeps W+1 inside a field.
    w1 = (min(W, total_weight) + 1) * REP
    d = (dp | H) - (w1 & NOTH)
    bad = (d & H) >> (B - 1)              # bit i*B set where dp[i] > W
    good = (~bad) & REP                   # bit i*B set where dp[i] <= W
    return (good.bit_length() - 1) // B


# ---------------------------------------------------------------- other methods

def _pareto(pairs):
    """Pareto-optimal (weight, value) pairs, sorted by weight with strictly
    increasing values; returns (weights, values) lists."""
    pairs.sort()
    ws = []
    vs = []
    best = -1
    for w, v in pairs:
        if v > best:
            if ws and ws[-1] == w:
                vs[-1] = v
            else:
                ws.append(w)
                vs.append(v)
            best = v
    return ws, vs


def _mitm(items, W):
    n = len(items)
    half = n // 2

    def enum(part):
        # all Pareto-optimal (weight, value) subsets of part, pruning
        # dominated subsets after each item so the list stays small
        cur = [(0, 0)]
        for w, v in part:
            new = [(a + w, b + v) for a, b in cur if a + w <= W]
            if not new:
                continue
            merged = cur + new
            merged.sort()
            pr = []
            best = -1
            for a, b in merged:
                if b <= best:
                    continue
                if pr and pr[-1][0] == a:
                    pr[-1] = (a, b)
                else:
                    pr.append((a, b))
                best = b
            cur = pr
        return cur

    A = enum(items[:half])
    B = enum(items[half:])
    ws = [a for a, _ in B]
    vs = [b for _, b in B]
    ans = 0
    for w, v in A:
        i = bisect_right(ws, W - w) - 1
        if i >= 0:
            t = v + vs[i]
            if t > ans:
                ans = t
    return ans


def _frontier(items, W):
    pairs = [(0, 0)]
    for w, v in items:
        new = [(a + w, b + v) for a, b in pairs if a + w <= W]
        if not new:
            continue
        merged = pairs + new
        merged.sort()
        pr = []
        best = -1
        for a, b in merged:
            if b <= best:
                continue
            if pr and pr[-1][0] == a:
                pr[-1] = (a, b)
            else:
                pr.append((a, b))
            best = b
        pairs = pr
    return pairs[-1][1] if pairs else 0


# ---------------------------------------------------------------- per-case solve

def _reduce_weight_class(pairs, W):
    """Of items sharing weight w, keep only the floor(W/w) most valuable."""
    pairs.sort()
    out = []
    i = 0
    m = len(pairs)
    while i < m:
        w = pairs[i][0]
        j = i
        while j < m and pairs[j][0] == w:
            j += 1
        k = W // w
        if j - i > k:
            out.extend(pairs[j - k:j])
        else:
            out.extend(pairs[i:j])
        i = j
    return out


def _solve_pairs(pairs, W, total_value, total_weight, max_w):
    n = len(pairs)
    if n == 1:
        return pairs[0][1]
    if n == 2:
        (w1, v1), (w2, v2) = pairs
        best = v1 if v1 > v2 else v2
        if w1 + w2 <= W and v1 + v2 > best:
            best = v1 + v2
        return best
    if n > 200:
        pairs = _reduce_weight_class(pairs, W)
        n = len(pairs)
        if n == 1:
            return pairs[0][1]
        total_value = 0
        total_weight = 0
        max_w = 0
        for w, v in pairs:
            total_value += v
            total_weight += w
            if w > max_w:
                max_w = w
        if total_weight <= W:
            return total_value
    # estimated costs (rough nanoseconds) of each exact method
    B = total_value.bit_length() + 1
    digits_cap = ((W + 1) * B + 29) // 30
    cost_cap = 15 * n * (digits_cap + 2) if digits_cap <= 300000 else _INF
    Bv = (total_weight + max_w).bit_length() + 1
    digits_val = ((total_value + 1) * Bv + 29) // 30
    cost_val = 15 * n * (digits_val + 2) if digits_val <= 300000 else _INF
    cost_mitm = _INF
    if n <= 40:
        cost_mitm = ((1 << (n // 2)) + (1 << (n - n // 2))) * 600
    # the frontier can grow to min(W, V) pairs; only trust it when that is
    # small, whatever the estimate says (a near-proportional value/weight
    # shape makes almost every subset Pareto-optimal)
    small_frontier = (W + 1 if W < total_value else total_value + 1) <= 200000
    cost_frontier = (
        n * (W + 1 if W < total_value else total_value + 1) * 150
        if small_frontier else _INF
    )
    if cost_cap <= cost_val and cost_cap <= cost_mitm and cost_cap <= cost_frontier:
        return _swar_cap(pairs, W, total_value)
    if cost_val <= cost_mitm and cost_val <= cost_frontier:
        return _swar_val(pairs, W, total_value, total_weight, max_w)
    if cost_mitm <= cost_frontier:
        return _mitm(pairs, W)
    return _frontier(pairs, W)


def _solve_nums(nums, s, N, W):
    if N == 0 or W == 0:
        return 0
    seg = nums[s:s + 2 * N]
    ws = seg[0::2]
    vs = seg[1::2]
    mx = max(ws)
    if mx <= W:
        total_w = sum(ws)
        total_v = sum(vs)
        if total_w <= W:
            return total_v
        pairs = [(w, v) for w, v in zip(ws, vs) if v]
        return _solve_pairs(pairs, W, total_v, total_w, mx)
    pairs = []
    ap = pairs.append
    total_w = 0
    total_v = 0
    mx = 0
    for w, v in zip(ws, vs):
        if w <= W and v:
            ap((w, v))
            total_w += w
            total_v += v
            if w > mx:
                mx = w
    if not pairs:
        return 0
    if total_w <= W:
        return total_v
    return _solve_pairs(pairs, W, total_v, total_w, mx)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = None
    for fn in os.listdir(in_dir):
        if fn.endswith(".in"):
            name = fn
            break
    if name is None:
        return
    with open(os.path.join(in_dir, name), "rb") as f:
        data = f.read()
    nums = list(map(int, data.split()))
    out = []
    idx = 1
    T = nums[0]
    for _ in range(T):
        N = nums[idx]
        W = nums[idx + 1]
        idx += 2
        out.append(str(_solve_nums(nums, idx, N, W)))
        idx += 2 * N
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(out))
        f.write("\n")


if __name__ == "__main__":
    main()
