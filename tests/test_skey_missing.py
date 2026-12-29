"""Un morceau sans tonalité S-KEY ne bloque pas l'espace dj."""
import numpy as np
import pandas as pd
import pytest

from scomix import mapping


def playlist(n, missing):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"file": [f"{i}.flac" for i in range(n)], "camelot": "5A", "tempo": 120.0 + np.arange(n) % 7,
                       "effnet": list(rng.normal(size=(n, 64)))})
    k = pd.DataFrame({"file": df["file"], "skey": "C Major", "skey_camelot": "8B", "skey_p": 0.9, "edma_camelot": "8B"})
    return df, k.iloc[missing:]


@pytest.mark.parametrize("n, missing", [(40, 0), (40, 1), (40, 3), (200, 10)])
def test_few_missing(n, missing, capsys):
    df = mapping.add_skey(*playlist(n, missing))
    assert df["skey_camelot"].tolist() == ["5A"] * missing + ["8B"] * (n - missing)
    assert df["skey"].isna().sum() == missing
    assert np.isfinite(mapping.build_features(df, "dj")).all()
    assert ("0.flac" in capsys.readouterr().out) == bool(missing)


@pytest.mark.parametrize("n, missing", [(40, 4), (200, 11), (40, 40)])
def test_unfinished_analysis_still_stops(n, missing):
    df = mapping.add_skey(*playlist(n, missing))
    assert "skey_camelot" not in df
    with pytest.raises(SystemExit):
        mapping.build_features(df, "dj")
