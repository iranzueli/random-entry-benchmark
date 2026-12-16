import pytest

from random_entry_benchmark.data import load_csv

MT5 = (
    "<DATE>\t<TIME>\t<OPEN>\t<HIGH>\t<LOW>\t<CLOSE>\t<TICKVOL>\t<VOL>\t<SPREAD>\n"
    "2024.01.02\t01:00:00\t10\t12\t9\t11\t1\t0\t0\n"
    "2024.01.02\t02:00:00\t11\t13\t10\t12\t1\t0\t0\n"
    "2024.01.03\t01:00:00\t12\t14\t11\t13\t1\t0\t0\n"
)


def test_mt5_export_and_resample(tmp_path):
    f = tmp_path / "mt5.csv"
    f.write_text(MT5, encoding="utf-8")
    df = load_csv(f)
    assert list(df.columns) == ["open", "high", "low", "close"]
    assert len(df) == 3
    d1 = load_csv(f, "D1")
    assert len(d1) == 2
    first = d1.iloc[0]
    assert (first["open"], first["high"], first["low"], first["close"]) == (10, 13, 9, 12)


def test_plain_csv(tmp_path):
    f = tmp_path / "plain.csv"
    f.write_text("Date,Open,High,Low,Close\n2024-01-02,1,2,0.5,1.5\n", encoding="utf-8")
    assert len(load_csv(f)) == 1


def test_inconsistent_bars_rejected(tmp_path):
    f = tmp_path / "bad.csv"
    f.write_text("date,open,high,low,close\n2024-01-02,1,0.9,0.5,0.8\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_csv(f)
