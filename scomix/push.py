"""Envoie la table de routes (et, avec --addon, l'add-on suiveur) sur la machine Home Assistant.

    sco-mix push            # data/route_table.json → <ha_ssh>:<ha_share>/route_table.json
    sco-mix push --addon    # copie aussi follower/ dans le dossier des add-ons locaux (/addons, ou /local_apps)

Le suiveur relit la table dès que le fichier change : pas besoin de le redémarrer.
"""
import argparse
import subprocess
from pathlib import Path

from .common import DATA
from .config import CFG

ADDON_SRC = Path(__file__).resolve().parent.parent / "follower"


def ssh(*cmd):
    subprocess.run(["ssh", CFG.ha_ssh, *cmd], check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sco-mix push")
    ap.add_argument("--addon", action="store_true", help="copier aussi l'add-on dans /addons")
    args = ap.parse_args(argv)
    if not CFG.ha_ssh:
        raise SystemExit("Indique ha_ssh dans sco-mix.toml.")
    table = DATA / "route_table.json"
    if not table.exists():
        raise SystemExit("Pas de data/route_table.json : lance d'abord `sco-mix routes`.")
    ssh("mkdir", "-p", CFG.ha_share)
    # écriture atomique : le suiveur ne lit jamais un fichier à moitié copié
    subprocess.run(["scp", "-q", str(table), f"{CFG.ha_ssh}:{CFG.ha_share}/route_table.json.tmp"], check=True)
    ssh("mv", f"{CFG.ha_share}/route_table.json.tmp", f"{CFG.ha_share}/route_table.json")
    print(f"→ {CFG.ha_ssh}:{CFG.ha_share}/route_table.json")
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
