import os, sys

# Lights Out minimum-press solver. (v2 write-first)
# Bitmask rows: bit (W-1-c) = column c (leftmost char = highest bit), so
# int(row_bytes, 2) parses a row and format(mask, '0{W}b') writes it.
# Chase with first row 0 gives a base press board; the residual on the last
# row is corrected by a precomputed table corr[residual] (press board of
# chasing an empty board with first row fix[residual]). Kernel (null space
# of the chase map) boards are enumerated for the minimum-weight solution.

_CACHE = {}
_SOLVE_CACHE = {}
_BOARD_RENDER = {}
_RENDER_CACHE = {}
_ROW_TABLE = {}

def _eff(p, full):
    return (p ^ (p << 1) ^ (p >> 1)) & full

_EFF_TAB = {}

def _chase(board, first, W, full):
    """Chase `board` (list of row masks) with first-row presses `first`.
    Returns (press_mask_int over H*W bits, residual on last row)."""
    H = len(board)
    eff_tab = _EFF_TAB.get(W)
    if eff_tab is None:
        eff_tab = [((x ^ (x << 1) ^ (x >> 1)) & full) for x in range(1 << W)]
        _EFF_TAB[W] = eff_tab
    presses = 0
    prev = 0  # presses[r-1]
    cur = first
    shift = 0
    # row 0 presses = first
    if cur:
        presses |= cur << shift
    for r in range(H - 1):
        # presses[r+1] = board[r] ^ eff(presses[r]) ^ presses[r-1]
        nxt = board[r] ^ eff_tab[cur] ^ prev
        shift += W
        presses |= nxt << shift
        prev, cur = cur, nxt
    if H == 1:
        resid = board[0] ^ eff_tab[cur]
    else:
        resid = board[H - 1] ^ eff_tab[cur] ^ prev
    return presses, resid

def _setup(H, W):
    key = (H, W)
    t = _CACHE.get(key)
    if t is not None:
        return t
    full = (1 << W) - 1
    zero = [0 for _ in range(H)]
    n = 1 << W
    # L(x) = residual of chasing empty board with first row x.
    # DP: L(x) = L(x without lowest bit) ^ col[bit]
    cols = []
    col_press = []
    for i in range(W):
        pm_i, resid = _chase(zero, 1 << i, W, full)
        cols.append(resid)
        col_press.append(pm_i)
    Ltab = [0] * n
    for x in range(1, n):
        lb = x & -x
        Ltab[x] = Ltab[x ^ lb] ^ cols[lb.bit_length() - 1]
    # corr[r] = press board (int) of chasing empty board with first row x,
    # first x recorded for each residual r.
    corr = [None] * n
    pm_dp = [0] * n
    for x in range(1, n):
        lb = x & -x
        pm_dp[x] = pm_dp[x ^ lb] ^ col_press[lb.bit_length() - 1]
    corr_w = [1 << 62] * n
    for x in range(n):
        r = Ltab[x]
        w = pm_dp[x].bit_count()
        if w < corr_w[r]:
            corr_w[r] = w
            corr[r] = pm_dp[x]
    # Kernel basis from {x : L(x) == 0}.
    piv = {}
    for x in range(n):
        if Ltab[x]:
            continue
        v = x
        while v:
            p = v.bit_length() - 1
            if p in piv:
                v ^= piv[p]
            else:
                piv[p] = v
                break
    kernel = []
    for v in piv.values():
        pm, _ = _chase(zero, v, W, full)
        kernel.append(pm)
    # All kernel-combination press boards (2^d, d <= 8).
    combos = [0]
    for kb in kernel:
        combos += [c ^ kb for c in combos]
    combos = sorted(((c.bit_count(), c) for c in combos), key=lambda t: t[0])
    t = (corr, combos, full)
    _CACHE[key] = t
    return t

def _solve(board, H, W):
    key = (H, W, tuple(board))
    hit = _SOLVE_CACHE.get(key)
    if hit is not None:
        return hit
    corr, combos, full = _setup(H, W)
    pm, resid = _chase(board, 0, W, full)
    c = corr[resid]
    if c is not None:
        pm ^= c
    if len(combos) <= 1 or not pm:
        _SOLVE_CACHE[key] = pm
        return pm
    if len(combos) > 1 and pm:
        best = pm
        best_w = best.bit_count()
        orig_w = best_w
        _bc = int.bit_count
        _it = iter(combos); next(_it)
        for wk, k in _it:
            if wk >= orig_w + best_w:
                break  # popcount(pm ^ k) >= wk - orig_w >= best_w
            cand = pm ^ k
            w = _bc(cand)
            if w < best_w:
                best_w = w
                best = cand
                if not best_w:
                    break
        pm = best
    _SOLVE_CACHE[key] = pm
    return pm

def _solve_bytes(data):
    lines = data.split(b"\n")
    idx = 0
    ntok = len(lines)
    try:
        T = int(lines[0])
    except Exception:
        return b""
    idx = 1
    out = []
    for _ in range(T):
        if idx >= ntok:
            break
        parts = lines[idx].split()
        idx += 1
        if len(parts) < 2:
            continue
        H = int(parts[0]); W = int(parts[1])
        board = []
        for _ in range(H):
            if idx < ntok:
                board.append(int(lines[idx], 2) if lines[idx] else 0)
                idx += 1
            else:
                board.append(0)
        if len(board) < H:
            board.extend([0] * (H - len(board)))
        _bkey = (H, W, tuple(board))
        rendered = _BOARD_RENDER.get(_bkey)
        if rendered is not None:
            out.append(rendered)
            continue
        pm = _solve(board, H, W)
        key = (H, W, pm)
        rendered = _RENDER_CACHE.get(key)
        if rendered is None:  # cache miss: render once
            full_mask = (1 << W) - 1
            table = _ROW_TABLE.get(W)
            if table is None:
                table = [format(v, '0' + str(W) + 'b').encode() for v in range(1 << W)]
                _ROW_TABLE[W] = table
            rendered = b"\n".join([table[(pm >> (r * W)) & full_mask] for r in range(H)])
            _RENDER_CACHE[key] = rendered
        _BOARD_RENDER[_bkey] = rendered
        out.append(rendered)
    if out:
        return b"\n".join(out) + b"\n"
    return b""

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isdir(in_dir):
        names = sorted(x for x in os.listdir(in_dir) if x.endswith(".in"))
        if names:
            for name in names:
                with open(os.path.join(in_dir, name), "rb") as fh:
                    data = fh.read()
                os.makedirs(out_dir, exist_ok=True)
                with open(os.path.join(out_dir, name[:-3] + ".out"), "wb") as fh:
                    fh.write(_solve_bytes(data))
            return
    data = sys.stdin.buffer.read()
    sys.stdout.buffer.write(_solve_bytes(data))

if __name__ == "__main__":
    main()
