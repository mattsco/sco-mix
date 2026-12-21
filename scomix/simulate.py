"""Soirées simulées sur le réseau de routes, avec la logique exacte du suiveur.

    sco-mix simulate [--runs 5] [--start N] [--table route_table.json] [--features-space]

Pour chaque soirée : un départ, puis le suiveur choisit le suivant jusqu'à ce que tout soit
joué. Avec des cycles, la soirée k prend le cycle k (modulo leur nombre), comme deux soirées de
suite. Mesures : pas médian, p95 et max (en distances au plus proche voisin sur la carte), sauts
(> 5) et pas hors réseau, tempo à 2,5 % ou moins, tonalités compatibles et mix long de Smart Fades,
et variété entre soirées parties du même morceau.

Une table 3D (`sco-mix routes --dims 3`, clé `xyz`) se mesure sur la carte 3D, et le suiveur y saute
vers le morceau le plus proche en 3D. `--features-space` mesure aussi les pas dans l'espace de départ
de t-SNE (PCA 30 des features de la table) : la seule mesure commune à une carte 2D et une carte 3D.
"""
import json
import argparse
import random
import sys
from pathlib import Path

import numpy as np

from .common import PL
from .routes import camelot_ok

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "follower"))
import follower as F  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix simulate")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--start", type=int, default=None, help="index du morceau de départ (défaut : au hasard)")
    ap.add_argument("--table", default=str(PL / "route_table.json"))
    ap.add_argument("--features-space", action="store_true",
                    help="mesurer aussi les pas dans l'espace de départ de t-SNE (PCA 30)")
    args = ap.parse_args(argv)
    net = F.Network(args.table)
    raw = json.loads(Path(args.table).read_text())
    xy = np.array(raw.get("xyz") or net.xy)   # table 3D : la carte 3D, pour les mesures et les sauts
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nn = np.median(D.min(1))
    net.dist = lambda a, b: D[a, b]
    print(f"{args.table} : carte {xy.shape[1]}D")
    Df = None
    if args.features_space:
        from .mapping import build_features, load, reduce
        df = load().set_index("file").loc[raw["files"]].reset_index()
        Xp = reduce(build_features(df, raw["features"]))
        Df = np.sqrt(((Xp[:, None] - Xp[None]) ** 2).sum(-1))
        np.fill_diagonal(Df, np.inf)
        Df = Df / np.median(Df.min(1))
    bpm = np.array(raw["view"]["bpm"]) if "view" in raw else None
    cam = raw["view"]["camelot"] if "view" in raw else None
    start = args.start if args.start is not None else random.Random(0).randrange(len(net.uris))
    seqs = []
    for seed in range(args.runs):
        random.seed(seed)
        net.night = seed
        cur, prev, played, seq = start, None, {start}, [start]
        while (nxt := net.choose(cur, played, prev)) is not None:
            played.add(nxt)
            seq.append(nxt)
            prev, cur = cur, nxt
        steps = D[seq[:-1], seq[1:]] / nn
        off = sum(b not in net.adj[a] for a, b in zip(seq, seq[1:]))
        seqs.append(seq)
        print(f"soirée {seed + 1} : {len(seq)}/{len(net.uris)} morceaux · longueur {steps.sum():.0f} · pas médian "
              f"{np.median(steps):.2f} · p95 {np.percentile(steps, 95):.2f} · max {steps.max():.2f}"
              f" · sauts (> 5) {(steps > 5).sum()} · pas hors réseau {off}")
        if Df is not None:
            fs = Df[seq[:-1], seq[1:]]
            print(f"    features : pas médian {np.median(fs):.2f} · p95 {np.percentile(fs, 95):.2f} · max {fs.max():.2f}")
        if bpm is not None:
            a, b = np.array(seq[:-1]), np.array(seq[1:])
            rel = np.abs(np.log(bpm[a] / bpm[b]))
            ok = np.array([camelot_ok(cam[x], cam[y]) for x, y in zip(a, b)])
            print(f"    tempo à 2,5 % ou moins {np.mean(rel <= np.log(1.025)):.2f} · tonalités compatibles {ok.mean():.2f}"
                  f" · mix long {np.mean((rel <= np.log(1.08)) & ok):.2f}")
    if len(seqs) > 1:
        k = min(50, len(seqs[0]))
        same = np.mean([np.mean([a == b for a, b in zip(seqs[i][:k], seqs[i + 1][:k])]) for i in range(len(seqs) - 1)])
        print(f"variété : {same:.0%} des {k} premiers morceaux à la même place d'une soirée à l'autre")
    r = np.random.default_rng(0).permutation(len(net.uris))
    print(f"référence, lecture aléatoire : pas médian {np.median(D[r[:-1], r[1:]] / nn):.2f}")
