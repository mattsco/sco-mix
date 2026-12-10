"""Soirées simulées sur le réseau de routes, avec la logique exacte du suiveur.

    sco-mix simulate [--runs 5] [--start N]

Pour chaque soirée : un départ, puis le suiveur choisit le suivant jusqu'à ce que tout soit
joué. Mesures : pas médian et p95 (en distances au plus proche voisin sur la carte), sauts
hors route (> 5), et variété entre soirées parties du même morceau.
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np

from .common import PL

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "follower"))
import follower as F  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix simulate")
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--start", type=int, default=None, help="index du morceau de départ (défaut : au hasard)")
    args = ap.parse_args(argv)
    net = F.Network(str(PL / "route_table.json"))
    xy = np.array(net.xy)
    D = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    np.fill_diagonal(D, np.inf)
    nn = np.median(D.min(1))
    start = args.start if args.start is not None else random.Random(0).randrange(len(net.uris))
    seqs = []
    for seed in range(args.runs):
        random.seed(seed)
        cur, played, seq = start, {start}, [start]
        while (nxt := net.choose(cur, played)) is not None:
            played.add(nxt)
            seq.append(nxt)
            cur = nxt
        steps = D[seq[:-1], seq[1:]] / nn
        seqs.append(seq)
        print(f"soirée {seed + 1} : {len(seq)}/{len(net.uris)} morceaux · pas médian {np.median(steps):.2f}"
              f" · p95 {np.percentile(steps, 95):.2f} · sauts hors route {(steps > 5).sum()}")
    if len(seqs) > 1:
        k = min(50, len(seqs[0]))
        same = np.mean([np.mean([a == b for a, b in zip(seqs[i][:k], seqs[i + 1][:k])]) for i in range(len(seqs) - 1)])
        print(f"variété : {same:.0%} des {k} premiers morceaux à la même place d'une soirée à l'autre")
    r = np.random.default_rng(0).permutation(len(net.uris))
    print(f"référence, lecture aléatoire : pas médian {np.median(D[r[:-1], r[1:]] / nn):.2f}")
