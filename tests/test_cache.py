"""Caches d'analyse : écriture atomique, fichiers modifiés, caches d'avant les empreintes."""
import os

import numpy as np
import pandas as pd
import pytest

from scomix import cache


def audio(folder, name, data=b"abc", mtime=1000.0):
    p = folder / name
    p.write_bytes(data)
    os.utime(p, (mtime, mtime))
    return p


def test_interrupted_write_keeps_old_file(tmp_path):
    out = tmp_path / "x.npz"
    cache.write_npz(out, files=np.array(["a"]))

    def cut(f):
        f.write(b"debut")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        cache.write_atomic(out, cut)
    assert np.load(out)["files"].tolist() == ["a"]
    assert [p.name for p in tmp_path.iterdir()] == ["x.npz"]


@pytest.mark.parametrize("data, mtime, redo", [(b"abc", 1000, False), (b"abc", 1001, False),
                                                (b"abcd", 1000, True), (b"abc", 5000, True), (b"abc", 10, True)])
def test_changed_file_is_redone(tmp_path, data, mtime, redo):
    p = audio(tmp_path, "a.flac")
    out = tmp_path / "t.parquet"
    cache.write_parquet(out, pd.DataFrame([{"file": "a.flac", "v": 1, **dict(zip(cache.STAMP, cache.stamp(p)))}]))
    audio(tmp_path, "a.flac", data, mtime)
    done, todo, changed = cache.open_table(out, [p])
    assert (len(done), len(todo), changed) == ((0, 1, 1) if redo else (1, 0, 0))


def test_legacy_table(tmp_path):
    """Sans empreinte : gardé si l'audio est plus vieux que le cache, refait sinon."""
    old, new = audio(tmp_path, "old.flac"), audio(tmp_path, "new.flac", mtime=3000)
    out = tmp_path / "t.parquet"
    pd.DataFrame({"file": ["old.flac", "new.flac", "other.flac"], "v": [1, 2, 3]}).to_parquet(out)
    os.utime(out, (2000, 2000))
    done, todo, changed = cache.open_table(out, [old, new])
    assert done["file"].tolist() == ["old.flac", "other.flac"] and todo == [new] and changed == 1
    assert done[cache.STAMP].to_numpy().tolist() == [[1000, 3], [2000, cache.UNKNOWN]]

    # le cache est réécrit : une autre playlist, lue plus tard, garde la date d'origine comme repère
    cache.write_parquet(out, done)
    assert cache.open_table(out, [audio(tmp_path, "other.flac", mtime=2500)])[2] == 1
    assert cache.open_table(out, [audio(tmp_path, "other.flac", mtime=1500)])[2] == 0


def test_legacy_npz_then_stamped(tmp_path):
    a, b = audio(tmp_path, "a.flac"), audio(tmp_path, "b.flac")
    out = tmp_path / "e.npz"
    np.savez(out, files=np.array(["a.flac"]), emb=np.ones((1, 4)))
    data, todo, changed = cache.open_npz(out, [a, b], ("emb",))
    assert todo == [b] and changed == 0
    cache.write_npz(out, files=np.array(data["files"] + ["b.flac"]),
                    stamps=np.array(data["stamps"] + [cache.stamp(b)]), emb=np.stack(data["emb"] + [np.zeros(4)]))
    assert cache.open_npz(out, [a, b], ("emb",))[1] == []
    audio(tmp_path, "a.flac", b"coupe")
    data, todo, changed = cache.open_npz(out, [a, b], ("emb",))
    assert data["files"] == ["b.flac"] and data["emb"][0].tolist() == [0] * 4 and todo == [a] and changed == 1


def test_missing_audio_keeps_analysis(tmp_path):
    out = tmp_path / "t.parquet"
    pd.DataFrame({"file": ["a.flac", "a.flac"], "v": [1, 2]}).to_parquet(out)
    done, todo, _ = cache.open_table(out, [])   # partage non monté : rien à relire, rien à jeter
    assert done["v"].tolist() == [1] and todo == []
