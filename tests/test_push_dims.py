"""`push` et `all` gardent en service une table 3D. ssh et scp sont remplacés par des scripts locaux."""
import json
import os
import subprocess
import sys

import pytest

ENV = {k: v for k, v in os.environ.items() if not k.startswith("SCOMIX_")}


def table(created, dims, files=("a", "b")):
    t = {"playlist": "Ma liste", "files": list(files), "created": created}
    return t | ({"xyz": [[0, 0, 0]] * len(files), "dims": 3} if dims == 3 else {})


@pytest.fixture
def home(tmp_path):
    (tmp_path / "bin").mkdir()
    for name, body in {"ssh": '[ -n "$SSH_DOWN" ] && { echo injoignable >&2; exit 255; }\nshift\nsh -c "$*"',
                       "scp": 'cp "$2" "${3#*:}"'}.items():
        p = tmp_path / "bin" / name
        p.write_text(f"#!/bin/sh\n{body}\n")
        p.chmod(0o755)
    (tmp_path / "sco-mix.toml").write_text(f'playlists = ["Ma liste"]\nha_ssh = "ha"\nha_share = "{tmp_path}/share"\n')
    pl, out = tmp_path / "data/playlists/ma-liste", tmp_path / "out/ma-liste"
    for d in (pl, out, tmp_path / "share"):
        d.mkdir(parents=True)
    (pl / "route_table.json").write_text(json.dumps(table("2026-02", 2)))
    (out / "route_table_3d.json").write_text(json.dumps(table("2026-03", 3)))
    return tmp_path


def run(home, *code_or_args, code=None, **env):
    cmd = [sys.executable, "-c", code] if code else [sys.executable, "-m", "scomix.cli", *code_or_args]
    return subprocess.run(cmd, cwd=home, capture_output=True, text=True,
                          env=ENV | {"PATH": f"{home}/bin:{ENV['PATH']}", "SCOMIX_CONFIG": str(home / "sco-mix.toml")} | env)


def served(home):
    return json.loads((home / "share/ma-liste.json").read_text())


@pytest.mark.parametrize("before, args, dims", [(None, [], 2), (2, [], 2), (3, [], 3),
                                                 (3, ["--dims", "2"], 2), (2, ["--dims", "3"], 3)])
def test_push(home, before, args, dims):
    if before:
        (home / "share/ma-liste.json").write_text(json.dumps(table("2026-01", before)))
    r = run(home, "push", *args)
    assert r.returncode == 0, r.stderr
    assert ("xyz" in served(home)) == (dims == 3) and served(home)["created"] > "2026-01"


def test_push_stops_rather_than_guess(home):
    live = home / "share/ma-liste.json"
    live.write_text(json.dumps(table("2026-01", 3)))
    assert run(home, "push", SSH_DOWN="1").returncode != 0
    (home / "out/ma-liste/route_table_3d.json").write_text(json.dumps(table("2026-01", 3, ("a", "c"))))
    r = run(home, "push")
    assert r.returncode != 0 and "routes --dims 3" in r.stderr
    (home / "out/ma-liste/route_table_3d.json").unlink()
    assert run(home, "push").returncode != 0
    assert served(home) == table("2026-01", 3)
    live.write_text("{coupé")
    assert run(home, "push").returncode != 0


@pytest.mark.parametrize("before, tail", [(3, ["routes", "routes --dims 3", "push --dims 3"]),
                                           (2, ["routes", "push --dims 2"])])
def test_all(home, before, tail):
    """Les étapes lancées par `all`, sans les exécuter."""
    (home / "share/ma-liste.json").write_text(json.dumps(table("2026-01", before)))
    r = run(home, code="""
import subprocess, sys
real = subprocess.run
def fake(cmd, **kw):
    if cmd[0] != sys.executable:
        return real(cmd, **kw)
    print("ETAPE", *cmd[5:])
subprocess.run = fake
sys.argv = ["sco-mix", "all"]
from scomix.cli import main
main()
""")
    assert r.returncode == 0, r.stderr
    steps = [l.removeprefix("ETAPE ") for l in r.stdout.splitlines() if l.startswith("ETAPE")]
    assert steps == ["fetch", "analyze", "map", *tail]
