"""Envoie la table de routes (et, avec --addon, l'add-on suiveur) sur la machine Home Assistant.

    sco-mix push            # table de la playlist → <ha_ssh>:<ha_share>/<slug>.json (une table par playlist)
    sco-mix push --addon    # copie aussi follower/ dans le dossier des add-ons locaux (/addons, ou /local_apps)
    sco-mix push --dims 3   # envoie la table 3D (out/<slug>/route_table_3d.json, `sco-mix routes --dims 3`) à la
                            # place de la 2D : le suiveur suit alors les cycles 3D (vue principale : la galaxie)
    sco-mix push --dims 2   # revient à la table 2D

Sans --dims, la table envoyée a les dimensions de celle qui est en service : une 3D n'est jamais remplacée par
une 2D sans qu'on le demande.

Le suiveur relit la table dès que le fichier change : pas besoin de le redémarrer.
"""
import argparse
import subprocess
from pathlib import Path

import json

from .common import OUT, PL
from .config import slug
from .config import CFG

ADDON_SRC = Path(__file__).resolve().parent.parent / "follower"


def ssh(*cmd):
    subprocess.run(["ssh", CFG.ha_ssh, *cmd], check=True)


def served_dims(playlist: str) -> int:
    """Dimensions de la table en service pour cette playlist : 3 si elle a une carte 3D, sinon 2 (ou pas de table)."""
    path = f"{CFG.ha_share}/{slug(playlist)}.json"
    r = subprocess.run(["ssh", CFG.ha_ssh, f"if [ -e {path} ]; then cat {path}; fi"], capture_output=True, text=True)
    choose = "choisis avec `sco-mix push --dims 2` ou `--dims 3`"
    if r.returncode:
        raise SystemExit(f"Impossible de lire la table en service ({path}) : {r.stderr.strip()}\n"
                         f"Rien n'est envoyé. Relance, ou {choose}.")
    if not r.stdout.strip():
        return 2
    try:
        table = json.loads(r.stdout)
    except ValueError:
        raise SystemExit(f"Table en service illisible ({path}) : rien n'est envoyé, {choose}.")
    return 3 if table.get("xyz") else 2


def check_same_tracks(table3: Path):
    """La table 3D est refaite à part : ne pas envoyer celle d'une ancienne version de la playlist."""
    if not (PL / "route_table.json").exists():
        return
    t2, t3 = json.loads((PL / "route_table.json").read_text()), json.loads(table3.read_text())
    if set(t2["files"]) != set(t3["files"]):
        raise SystemExit(f"{table3} n'a pas les mêmes morceaux que la table 2D : relance `sco-mix routes --dims 3`.")
    if t3["created"] < t2["created"]:
        print("attention : table 3D plus ancienne que la 2D ; `sco-mix routes --dims 3` pour la refaire")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix push")
    ap.add_argument("--addon", action="store_true", help="copier aussi l'add-on dans /addons")
    ap.add_argument("--dims", type=int, choices=(2, 3), help="table 2D ou 3D (défaut : comme celle en service)")
    args = ap.parse_args(argv)
    if not CFG.ha_ssh:
        raise SystemExit("Indique ha_ssh dans sco-mix.toml.")
    dims = args.dims or served_dims(CFG.playlist)
    table = PL / "route_table.json" if dims == 2 else OUT / "route_table_3d.json"
    if not table.exists():
        raise SystemExit(f"Pas de {table} : lance d'abord `sco-mix routes{' --dims 3' if dims == 3 else ''}`.")
    if dims == 3:
        check_same_tracks(table)
    name = f"{slug(CFG.playlist)}.json"
    ssh("mkdir", "-p", CFG.ha_share)
    # écriture atomique : le suiveur ne lit jamais un fichier à moitié copié
    subprocess.run(["scp", "-q", str(table), f"{CFG.ha_ssh}:{CFG.ha_share}/{name}.tmp"], check=True)
    ssh("mv", f"{CFG.ha_share}/{name}.tmp", f"{CFG.ha_share}/{name}")
    print(f"→ {CFG.ha_ssh}:{CFG.ha_share}/{name} ({dims}D)")
    # ancienne table unique (versions ≤ 0.1) : la retirer si c'est celle de cette playlist
    old = subprocess.run(["ssh", CFG.ha_ssh, f"cat {CFG.ha_share}/route_table.json 2>/dev/null"],
                         capture_output=True, text=True).stdout
    if old and json.loads(old).get("playlist") == CFG.playlist:
        ssh("rm", f"{CFG.ha_share}/route_table.json")
        print("  ancienne table route_table.json retirée")
    if args.addon:
        # le dossier des add-ons locaux s'appelle /addons, ou /local_apps depuis que HA parle d'« apps »
        root = subprocess.run(["ssh", CFG.ha_ssh, "ls -d /addons /local_apps 2>/dev/null | head -1"],
                              capture_output=True, text=True, check=True).stdout.strip()
        if not root:
            raise SystemExit("Ni /addons ni /local_apps sur la machine Home Assistant (add-on SSH avec accès complet ?).")
        dest = f"{root}/sco_mix_follower"
        ssh("mkdir", "-p", dest)
        files = [str(p) for p in ADDON_SRC.iterdir() if p.is_file()]
        subprocess.run(["scp", "-q", *files, f"{CFG.ha_ssh}:{dest}/"], check=True)
        print(f"→ {dest} : `ha store reload`, puis installer « sco-mix follower » (local_sco_mix_follower).")
