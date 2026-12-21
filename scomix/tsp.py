"""Cycle hamiltonien court sur une matrice de coûts : recherche locale itérée (ILS), compilée par numba.

Aucune dépendance de plus que numpy et numba (déjà là pour umap-learn). La méthode est celle des
meilleurs du Traveling Santa Problem de Kaggle (2012), à l'échelle de quelques centaines de morceaux :

- départ : plus proche voisin depuis un morceau tiré au sort ;
- recherche locale, sur les K plus proches voisins de chaque morceau (pour le coût), avec des bits
  « à revoir » (don't look bits) :
  * 2-opt : retirer deux arêtes, reconnecter en inversant le chemin entre elles ;
  * Or-opt : déplacer un bout de 1 à 3 morceaux ailleurs dans le cycle, dans un sens ou dans l'autre
    (un 3-opt restreint, le « moveSegments » de wleite) ;
- perturbation : double pont local (segment A B C D → A C B D, un 4-opt que 2-opt et Or-opt ne
  savent pas défaire), suivi d'une recherche locale autour des 8 extrémités ; on garde le résultat
  s'il n'est pas plus cher (sinon on revient en arrière) ;
- redémarrages : plusieurs départs, on garde le meilleur.

Plusieurs cycles différents (Rudolph, 3e du même concours) : après un premier cycle, le coût de ses
arêtes est multiplié par une pénalité et on recommence ; le second cycle évite ces arêtes tant que le
détour ne coûte pas plus que la pénalité.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _cost(C, t):
    n = len(t)
    s = 0.0
    for i in range(n):
        s += C[t[i], t[(i + 1) % n]]
    return s


@njit(cache=True)
def _nearest_tour(C, start):
    n = C.shape[0]
    t = np.empty(n, np.int64)
    seen = np.zeros(n, np.bool_)
    t[0] = start
    seen[start] = True
    for k in range(1, n):
        a = t[k - 1]
        best, bc = -1, np.inf
        for v in range(n):
            if not seen[v] and C[a, v] < bc:
                best, bc = v, C[a, v]
        t[k] = best
        seen[best] = True
    return t


@njit(cache=True)
def _reverse(t, pos, i, j):
    """Inverse le chemin des positions i à j (cyclique, inclus) ; ou son complément s'il est plus court."""
    n = len(t)
    L = (j - i) % n + 1
    if 2 * L > n:            # même cycle non orienté, moins d'échanges
        i, j = (j + 1) % n, (i - 1) % n
        L = n - L
    for _ in range(L // 2):
        a, b = t[i], t[j]
        t[i], t[j] = b, a
        pos[b], pos[a] = i, j
        i = (i + 1) % n
        j = (j - 1) % n


@njit(cache=True)
def _move_segment(t, pos, i, L, u, flip):
    """Déplace le bout des positions i…i+L-1 juste après le morceau u (hors du bout), retourné si flip."""
    n = len(t)
    seg = np.empty(L, np.int64)
    for k in range(L):
        seg[k] = t[(i + k) % n]
    if flip:
        seg = seg[::-1].copy()
    out = np.empty(n, np.int64)
    m = 0
    p = (i + L) % n          # le reste du cycle, dans l'ordre, à partir du morceau qui suit le bout
    for _ in range(n - L):
        v = t[p]
        out[m] = v
        m += 1
        if v == u:
            for k in range(L):
                out[m] = seg[k]
                m += 1
        p = (p + 1) % n
    for k in range(n):
        t[k] = out[k]
        pos[out[k]] = k


@njit(cache=True)
def _local_search(C, N, t, pos, active, queue, qlen):
    """2-opt + Or-opt sur les listes de voisins, jusqu'à ce qu'aucun morceau actif ne s'améliore."""
    n = len(t)
    K = N.shape[1]
    eps = 1e-9
    while qlen > 0:
        qlen -= 1
        a = queue[qlen]
        active[a] = False
        improved = False
        # --- 2-opt : arête (a, succ a) ou (pred a, a), contre une arête partant d'un voisin c de a
        for d in (1, -1):
            pa = pos[a]
            b = t[(pa + d) % n]
            for k in range(K):
                c = N[a, k]
                if C[a, c] >= C[a, b] - eps:
                    break
                pc = pos[c]
                e = t[(pc + d) % n]
                if c == b or e == a:
                    continue
                delta = C[a, c] + C[b, e] - C[a, b] - C[c, e]
                if delta < -eps:
                    if d == 1:
                        _reverse(t, pos, (pa + 1) % n, pc)      # a [b … c] e → a c … b e
                    else:
                        _reverse(t, pos, pc, (pa - 1) % n)      # e [c … b] a → e b … c a
                    for v in (a, b, c, e):
                        if not active[v]:
                            active[v] = True
                            queue[qlen] = v
                            qlen += 1
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue
        # --- Or-opt : le bout de L morceaux qui commence en a (vers l'avant), déplacé ailleurs
        for L in range(1, 4):
            if L + 2 > n:
                break
            i = pos[a]
            f, l = t[i], t[(i + L - 1) % n]
            p, q = t[(i - 1) % n], t[(i + L) % n]
            gain = C[p, f] + C[l, q] - C[p, q]
            if gain <= eps:
                continue
            best, bu, bflip = -eps, -1, False
            for end in range(2):
                x = f if end == 0 else l
                for k in range(K):
                    c = N[x, k]
                    if C[x, c] >= gain:
                        break
                    inseg = False
                    for m in range(L):
                        if t[(i + m) % n] == c:
                            inseg = True
                    if inseg:
                        continue
                    for side in range(2):           # arête (c, succ c) ou (pred c, c)
                        pc = pos[c]
                        if side == 0:
                            u, v = c, t[(pc + 1) % n]
                        else:
                            u, v = t[(pc - 1) % n], c
                        inseg2 = False
                        for m in range(L):
                            w = t[(i + m) % n]
                            if w == u or w == v:
                                inseg2 = True
                        if inseg2 or (u == p and v == q):
                            continue
                        add0 = C[u, f] + C[l, v] - C[u, v]
                        add1 = C[u, l] + C[f, v] - C[u, v]
                        if add0 - gain < best:
                            best, bu, bflip = add0 - gain, u, False
                        if add1 - gain < best:
                            best, bu, bflip = add1 - gain, u, True
            if bu >= 0:
                v = t[(pos[bu] + 1) % n]
                _move_segment(t, pos, i, L, bu, bflip)
                for w in (p, q, bu, v, f, l):
                    if not active[w]:
                        active[w] = True
                        queue[qlen] = w
                        qlen += 1
                improved = True
                break
    return qlen


@njit(cache=True)
def _ils(C, N, t, kicks, span, seed):
    np.random.seed(seed)
    n = len(t)
    pos = np.empty(n, np.int64)
    for k in range(n):
        pos[t[k]] = k
    active = np.ones(n, np.bool_)
    queue = np.empty(n, np.int64)
    for k in range(n):
        queue[k] = t[n - 1 - k]
    _local_search(C, N, t, pos, active, queue, n)
    cur = _cost(C, t)
    bt, bpos = t.copy(), pos.copy()
    if n < 8:
        return t, cur
    for _ in range(kicks):
        # double pont local : 3 coupes à moins de `span` positions d'un point tiré au sort
        s = np.random.randint(n)
        cuts = np.sort(np.random.choice(min(span, n - 1) - 1, 3, replace=False) + 1)
        a1, a2, a3 = cuts[0], cuts[1], cuts[2]
        ends = np.empty(8, np.int64)
        seg = np.empty(a3, np.int64)
        for k in range(a3):
            seg[k] = t[(s + 1 + k) % n]
        # t[s] | B = seg[0:a1] | C = seg[a1:a2] | D = seg[a2:a3] | reste  →  t[s] C B D
        m = 0
        for k in range(a1, a2):
            t[(s + 1 + m) % n] = seg[k]
            m += 1
        for k in range(0, a1):
            t[(s + 1 + m) % n] = seg[k]
            m += 1
        for k in range(m):
            pos[t[(s + 1 + k) % n]] = (s + 1 + k) % n
        ends[0], ends[1], ends[2], ends[3] = t[s], seg[0], seg[a1 - 1], seg[a1]
        ends[4], ends[5], ends[6], ends[7] = seg[a2 - 1], seg[a2] if a2 < a3 else t[(s + 1 + a3) % n], t[(s + a3) % n], t[(s + 1 + a3) % n]
        qlen = 0
        for v in ends:
            if not active[v]:
                active[v] = True
                queue[qlen] = v
                qlen += 1
        _local_search(C, N, t, pos, active, queue, qlen)
        new = _cost(C, t)
        if new <= cur + 1e-9:
            cur = new
            bt[:] = t
            bpos[:] = pos
        else:
            t[:] = bt
            pos[:] = bpos
    return bt, cur


def neighbours(C, k=12):
    """Les k morceaux les moins chers depuis chacun (liste de candidats de la recherche locale)."""
    C = C.copy()
    np.fill_diagonal(C, np.inf)
    k = min(k, len(C) - 1)
    N = np.argpartition(C, k - 1, axis=1)[:, :k]
    order = np.take_along_axis(C, N, 1).argsort(1)
    return np.take_along_axis(N, order, 1).astype(np.int64)


def solve(C, restarts=8, kicks=None, k=12, seed=0) -> tuple[list[int], float]:
    """Le cycle le moins cher trouvé sur la matrice (symétrique) C : liste des indices, sans répéter le premier."""
    C = np.ascontiguousarray(C, dtype=np.float64)
    n = len(C)
    if n <= 3:
        return list(range(n)), float(_cost(C, np.arange(n)))
    N = neighbours(C, k)
    kicks = kicks if kicks is not None else 40 * n
    rng = np.random.default_rng(seed)
    best, bc = None, np.inf
    for r in range(restarts):
        t = _nearest_tour(C, int(rng.integers(n)))
        t, c = _ils(C, N, t, kicks, 50, int(rng.integers(2**31)))
        if c < bc - 1e-9:
            best, bc = t.copy(), c
    return [int(v) for v in best], float(bc)


def edges(tour) -> set:
    return {(min(a, b), max(a, b)) for a, b in zip(tour, tour[1:] + tour[:1])}


def alternatives(C, count, penalty, **kw) -> list[list[int]]:
    """`count` cycles : le meilleur, puis chacun en pénalisant (× penalty) les arêtes des précédents."""
    P = np.ones_like(C, dtype=np.float64)
    tours, seed = [], kw.pop("seed", 0)
    for k in range(count):
        t, _ = solve(C * P, seed=seed + k, **kw)
        tours.append(t)
        for a, b in edges(t):
            P[a, b] *= penalty
            P[b, a] *= penalty
    return tours
