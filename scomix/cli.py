"""sco-mix : carte t-SNE d'une playlist Music Assistant, routes de morceaux voisins, mix sur les routes.

    sco-mix [-p "Playlist"] <commande>   (défaut : la première de `playlists` dans sco-mix.toml)

    sco-mix fetch              lire la playlist dans Music Assistant
    sco-mix analyze [--clap]   features librosa, Discogs-EffNet, tonalités S-KEY et EDMA (+ CLAP)
    sco-mix map                t-SNE, UMAP, clusters → out/map.html
    sco-mix routes             grand cycle par tous les morceaux → data/playlists/<slug>/route_table.json, out/<slug>/roads.js
    sco-mix map|routes --dims 3   essai 3D, à côté de la 2D : voisinages comparés ; cycles → out/<slug>/route_table_3d.json
    sco-mix push [--addon] [--dims 2|3]   table de routes (et add-on) → machine Home Assistant ; sans --dims,
                               2D ou 3D comme la table en service
    sco-mix follow [--dry-run] [--duration 30]   suiveur ici (test), au lieu de l'add-on
    sco-mix simulate [--runs 5]  soirées simulées sur les routes : pas, sauts, variété
    sco-mix eval               comparer les espaces de features
    sco-mix all                fetch, analyze, map, routes, push, pour chaque playlist de `playlists`
                               (en 3D aussi si la table en service est en 3D)
    sco-mix testkit gen|table  jeu de test synthétique pour écouter les transitions (voir scomix/testkit.py)
    sco-mix tracks audit|clean <dossier> [--apply]   contrôle des fichiers audio : silences, sonie, écrêtage, stéréo,
                               faux sans-perte, tags, pochettes, doublons ; clean corrige sans perte (voir scomix/tracks.py)
"""
import sys


def main():
    import os
    argv = sys.argv[1:]
    if argv[:1] in (["-p"], ["--playlist"]) and len(argv) > 1:
        os.environ["SCOMIX_PLAYLIST"] = argv[1]   # lu par config.py, importé après
        argv = argv[2:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "fetch":
        from . import fetch
        fetch.main(rest)
    elif cmd == "analyze":
        from . import features, effnet, keys
        features.main()
        effnet.main()
        keys.main()
        if "--clap" in rest:
            from . import clap
            clap.main()
    elif cmd == "map":
        from . import mapping
        mapping.main(rest)
    elif cmd == "routes":
        from . import routes
        routes.main(rest)
    elif cmd == "push":
        from . import push
        push.main(rest)
    elif cmd == "follow":
        import runpy
        from pathlib import Path
        from .config import CFG
        sys.argv = ["follower", "--ma-url", CFG.ma_url, "--token", CFG.ma_token,
                    "--table", str(CFG.data_dir / "playlists"), *rest]
        runpy.run_path(str(Path(__file__).resolve().parent.parent / "follower" / "follower.py"), run_name="__main__")
    elif cmd == "simulate":
        from . import simulate
        simulate.main(rest)
    elif cmd == "testkit":
        from . import testkit
        testkit.main(rest)
    elif cmd == "tracks":
        from . import tracks
        tracks.main(rest)
    elif cmd == "eval":
        from . import eval as ev
        ev.main(rest)
    elif cmd == "all":
        import subprocess
        from .config import CFG
        names = [os.environ["SCOMIX_PLAYLIST"]] if os.environ.get("SCOMIX_PLAYLIST") else CFG.playlists
        for name in names:   # un processus par playlist : chemins et config propres à chacune
            print(f"=== {name}", flush=True)
            run = lambda *step: subprocess.run([sys.executable, "-m", "scomix.cli", "-p", name, *step], check=True)
            for step in ("fetch", "analyze", "map", "routes"):
                run(step)
            # une table 3D en service reste en 3D (voir push.py) : ses cycles sont refaits aussi
            dims = 2
            if CFG.ha_ssh:
                from .push import served_dims
                dims = served_dims(name)
            if dims == 3:
                run("routes", "--dims", "3")
            run("push", "--dims", str(dims))
    else:
        raise SystemExit(f"Commande inconnue : {cmd}\n{__doc__}")


if __name__ == "__main__":
    main()
