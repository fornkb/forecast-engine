from __future__ import annotations

import socket

from engine.cli import _port_in_use


def test_port_with_a_listener_is_reported_busy():
    """A second viewer on a busy port does not fail on its own; it leaves the
    old one answering. The check has to catch that before starting."""
    with socket.socket() as listener:
        listener.bind(("localhost", 0))
        listener.listen()
        assert _port_in_use(listener.getsockname()[1])


def test_free_port_is_not_reported_busy():
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = probe.getsockname()[1]
    assert not _port_in_use(port)


def test_backtest_without_features_computes_volume_segments(tmp_path, client, history):
    """`engine backtest` right after `engine ingest` (as Add client in the web app does) must
    compute the series profiles itself, volume segments included, instead of crashing."""
    from engine.cli import _ensure_profiles
    from engine.store import EngineStore

    store = EngineStore(client.client_id, root=tmp_path)
    profiles = _ensure_profiles(store, client, history)
    assert "volume_segment" in profiles.columns
    assert set(store.load_series_profiles()["volume_segment"].to_list()) <= {"Head", "Mid", "Tail"}


def test_forecast_keeps_series_the_backtest_could_not_choose_a_model_for(tmp_path, monkeypatch):
    """A series too new for the backtest (or added since) has no model choice. It must still
    be forecast, with the baseline model, not silently left out of the forecast and export."""
    import polars as pl
    from reason_kit import make_client, seed_store
    from typer.testing import CliRunner

    from engine import cli as engine_cli

    client = make_client(tmp_path)
    store, _ = seed_store(tmp_path)  # series B1, B2 and J1
    backtest = store.start_run("backtest", {})
    store.write_model_selection(
        backtest,
        pl.DataFrame(
            {"series_id": ["B1", "B2"], "model": ["naive", "naive"], "score": [1.0, 1.0],
             "metric": ["mae", "mae"]}
        ),
    )  # fmt: skip
    monkeypatch.setattr(engine_cli, "_load", lambda client_id: (client, store))
    result = CliRunner().invoke(
        engine_cli.app, ["forecast", "--client", "testwater", "--horizon", "2"]
    )
    assert result.exit_code == 0, result.output
    stored = store.load_forecasts(store.latest_run("forecast"))
    models = dict(stored.select("series_id", "model").unique().iter_rows())
    assert models == {"B1": "naive", "B2": "naive", "J1": client.models.baseline}
