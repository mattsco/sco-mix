"""Réseau de routes sur la carte t-SNE → data/playlists/<slug>/route_table.json (suiveur) + out/<slug>/roads.js (page).

    sco-mix routes [--fold 6]

Une route ne relie que des morceaux voisins **sur la carte** :

1. arbre couvrant minimal (euclidien) des points t-SNE : le réseau le plus court qui
   relie tous les morceaux, chacun à un voisin proche ;
2. découpage en routes (décomposition en plus longs chemins) : la route principale
   est le plus long chemin de l'arbre ; à chaque embranchement, la branche la plus
   longue continue la route, les autres deviennent de nouvelles routes qui partent
   de ce point (une intersection) ;
3. les branches de `--fold` morceaux ou moins sont repliées dans la route voisine
   (aller-retour court), pour que chaque morceau soit sur une route sans multiplier
   les routes de deux morceaux.

L'espace et les coordonnées sont ceux de la carte en cours (out/clusters_<features>.csv,
écrit par `sco-mix map` avec out/map.html) : relancer `sco-mix routes` après `sco-mix map`.

route_table.json ne contient que des identifiants Music Assistant, des positions
sur la carte et les routes (listes d'indices) : c'est tout ce dont le suiveur a besoin.
"""
import argparse
import json
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import pdist, squareform

from .common import OUT, PL, WEB
from .config import CFG


def camelot_ok(a: str, b: str) -> bool:
    na, nb = int(a[:-1]), int(b[:-1])
    d = min((na - nb) % 12, (nb - na) % 12)
    return d == 0 or (a[-1] == b[-1] and d == 1)


def tree(Y):
    D = squareform(pdist(Y))
    T = minimum_spanning_tree(D).tocoo()
    adj = defaultdict(list)
    for a, b in zip(T.row, T.col):
        adj[a].append(b)
        adj[b].append(a)
    return D, adj


def farthest(adj, D, src):
    dist, stack = {src: 0.0}, [src]
    while stack:
        u = stack.pop()
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + D[u, v]
                stack.append(v)
    return max(dist, key=dist.get)


def decompose(adj, D):
    """Décomposition en plus longs chemins depuis une extrémité du diamètre."""
    root = farthest(adj, D, farthest(adj, D, 0))
    parent, order, seen = {root: -1}, [root], {root}
    for u in order:  # BFS
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                parent[v] = u
                order.append(v)
    children = defaultdict(list)
    for v in order[1:]:
        children[parent[v]].append(v)
    height = {}
    for u in reversed(order):  # nombre de morceaux de la plus longue descente
        height[u] = 1 + max((height[c] for c in children[u]), default=0)

    roads, stack = [], [(root, None, None)]
    while stack:
        v, junction, proad = stack.pop()
        rid = len(roads)
        nodes = [] if junction is None else [junction]
        cur = v
        while True:
            nodes.append(cur)
            kids = children[cur]
            if not kids:
                break
            best = max(kids, key=lambda c: height[c])
            for k in kids:
                if k != best:
                    stack.append((k, cur, rid))
            cur = best
        roads.append({"nodes": nodes, "parent": proad, "junction": junction})
    return roads


def fold(roads, D, max_len):
    """Replie les branches courtes (sans route fille) dans leur route mère.

    La branche t1…tk part de la jonction j. Deux insertions possibles dans la mère
    (… u, j, w …) : u, tk…t1, j, w  ou  u, j, t1…tk, w ; on garde celle dont le
    saut de retour (u→tk ou tk→w) est le plus court.
    """
    alive = [True] * len(roads)
    nkids = defaultdict(int)
    for r in roads:
        if r["parent"] is not None:
            nkids[r["parent"]] += 1
    for rid in range(len(roads) - 1, 0, -1):  # les filles sont créées après leur mère
        r = roads[rid]
        tour = r["nodes"][1:]
        if len(tour) > max_len or nkids[rid]:
            continue
        p = roads[r["parent"]]["nodes"]
        i = p.index(r["junction"])
        before = D[p[i - 1], tour[-1]] if i > 0 else np.inf
        after = D[tour[-1], p[i + 1]] if i + 1 < len(p) else 0.0
        if before < after:
            p[i:i] = tour[::-1]
        else:
            p[i + 1:i + 1] = tour
        alive[rid] = False
        nkids[r["parent"]] -= 1
    kept = [i for i, a in enumerate(alive) if a]
    new_id = {old: k for k, old in enumerate(kept)}
    return [{"nodes": roads[o]["nodes"], "junction": roads[o]["junction"],
             "parent": None if roads[o]["parent"] is None else new_id[roads[o]["parent"]]} for o in kept]


def step_stats(roads, D, nn, tempo, cam):
    hops, dt, ok = [], [], []
    for r in roads:
        for a, b in zip(r["nodes"], r["nodes"][1:]):
            hops.append(D[a, b] / nn)
            dt.append(abs(tempo[a] - tempo[b]))
            ok.append(camelot_ok(cam[a], cam[b]))
    return np.array(hops), np.array(dt), np.array(ok)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix routes")
    ap.add_argument("--fold", type=int, default=6, help="taille max d'une branche repliée dans sa voisine")
    args = ap.parse_args(argv)

    html = (OUT / "map.html").read_text()
    features = re.search(r'"features": "([a-z_]+)"', html).group(1)
    clusters = json.loads(re.search(r'"clusters": (\{.*?\}\}), "features"', html).group(1))
    df = pd.read_csv(OUT / f"clusters_{features}.csv")
    Y = df[["tsne_x", "tsne_y"]].to_numpy()
    tempo = df["tempo"].to_numpy()
    # tonalité S-KEY (celle de Smart Fades, keys.py) si elle est calculée, sinon Krumhansl
    skey = "skey_camelot" in df and df["skey_camelot"].notna().all()
    cam = df["skey_camelot" if skey else "camelot"].tolist()

    D, adj = tree(Y)
    nn = np.median(np.sort(D, axis=1)[:, 1])  # distance médiane au plus proche voisin
    roads = fold(decompose(adj, D), D, args.fold)

    # orientation de la route principale : du côté le plus lent vers le plus rapide
    m = roads[0]["nodes"]
    if tempo[m[:15]].mean() > tempo[m[-15:]].mean():
        m.reverse()

    # nom : style du cluster de départ → d'arrivée, et plage de tempo
    lab = df["cluster"].to_numpy()

    def style(c):
        d = clusters[str(int(c))]
        return (d.get("styles") or d.get("genres"))[0]

    for k, r in enumerate(roads):
        ns = r["nodes"]
        q = max(3, len(ns) // 3)
        a, b = style(np.bincount(lab[ns[:q]]).argmax()), style(np.bincount(lab[ns[-q:]]).argmax())
        t = np.percentile(tempo[ns], [10, 90])
        r["name"] = f"Route {k + 1} · {a}{' → ' + b if b != a else ''} · {t[0]:.0f}-{t[1]:.0f} BPM"

    hops, dt, ok = step_stats(roads, D, nn, tempo, cam)
    sizes = sorted((len(r["nodes"]) for r in roads), reverse=True)
    covered = len({v for r in roads for v in r["nodes"]})
    print(f"{features} · {len(roads)} routes · {covered}/{len(df)} morceaux couverts · tailles {sizes[:8]}…{sizes[-3:]}")
    print(f"pas (en distances au plus proche voisin) : médiane {np.median(hops):.2f}, p95 {np.percentile(hops, 95):.2f}, max {hops.max():.2f}")
    rel = np.array([abs(np.log(tempo[a] / tempo[b])) for r in roads for a, b in zip(r["nodes"], r["nodes"][1:])])
    print(f"écart de tempo médian {np.median(dt):.1f} BPM, à 2,5 % ou moins {np.mean(rel <= np.log(1.025)):.2f}"
          f" · tonalités compatibles ({'S-KEY' if skey else 'Krumhansl'}) {ok.mean():.2f}"
          f" · mix long de Smart Fades (≤ 8 % et compatibles) {np.mean((rel <= np.log(1.08)) & ok):.2f}")

    # table du suiveur : URI Music Assistant de chaque morceau (sinon son nom de fichier)
    uri = {}
    if (PL / "tracks.parquet").exists():
        t = pd.read_parquet(PL / "tracks.parquet")
        uri = dict(zip(t["file"], t["uri"]))
    table = {
        "playlist": CFG.playlist,
        "features": features,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tracks": [uri.get(f, f) for f in df["file"]],
        "files": df["file"].tolist(),
        "xy": np.round(Y, 3).tolist(),
        "roads": [[int(i) for i in r["nodes"]] for r in roads],
    }
    PL.mkdir(parents=True, exist_ok=True)
    (PL / "route_table.json").write_text(json.dumps(table, ensure_ascii=False))

    data = {
        "features": features,
        "roads": [{"name": r["name"], "files": [df["file"].iloc[i] for i in r["nodes"]],
                   "parent": r["parent"]} for r in roads],
    }
    (OUT / "roads.js").write_text("window.ROADS = " + json.dumps(data, ensure_ascii=False) + ";\n")
    shutil.copy(WEB / "routes.js", OUT / "routes.js")
    print(f"→ {PL / 'route_table.json'} (suiveur), {OUT / 'roads.js'} (page)")


if __name__ == "__main__":
    main()
