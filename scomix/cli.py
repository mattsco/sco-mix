"""sco-mix : carte t-SNE d'une playlist Music Assistant, routes de morceaux voisins, mix sur les routes.

    sco-mix fetch              lire la playlist dans Music Assistant
    sco-mix analyze [--clap]   features librosa + embedding Discogs-EffNet (+ CLAP)
    sco-mix map                t-SNE, UMAP, clusters → out/map.html
    sco-mix routes             réseau de routes → data/route_table.json, out/roads.js
    sco-mix push [--addon]     table de routes (et add-on) → machine Home Assistant
    sco-mix follow [--dry-run] lancer le suiveur ici (test), au lieu de l'add-on
    sco-mix eval               comparer les espaces de features
    sco-mix all                fetch, analyze, map, routes, push
"""
import sys


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return
    cmd, rest = argv[0], argv[1:]
    if cmd == "fetch":
        from . import fetch
        fetch.main(rest)
    elif cmd == "analyze":
        from . import features, effnet
        features.main()
        effnet.main()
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
        from .config import CFG
        from .common import DATA
        sys.argv = ["follower", "--ma-url", CFG.ma_url, "--token", CFG.ma_token,
                    "--table", str(DATA / "route_table.json"), *rest]
        runpy.run_path(str(__import__("pathlib").Path(__file__).resolve().parent.parent / "follower" / "follower.py"),
                       run_name="__main__")
    elif cmd == "eval":
        from . import eval as ev
        ev.main(rest)
    elif cmd == "all":
        from . import fetch, features, effnet, mapping, routes, push
        fetch.main([])
        features.main()
        effnet.main()
        mapping.main([])
        routes.main([])
        push.main([])
    else:
        raise SystemExit(f"Commande inconnue : {cmd}\n{__doc__}")
