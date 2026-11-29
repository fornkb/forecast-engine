"""API keys come from a git-ignored .env file; the terminal's own values win."""

from __future__ import annotations

from engine.config.envfile import load_env


def test_env_file_sets_missing_keys_only(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text(
        "# keys\n"
        "OPENAI_API_KEY=sk-file\n"
        'export GEMINI_API_KEY="g key"\n'
        "ANTHROPIC_API_KEY=a-file  # comment\n"
        "EMPTY_ONE=\n"
        "not a line\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("EMPTY_ONE", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "a-terminal")
    assert load_env(path) == ["OPENAI_API_KEY", "GEMINI_API_KEY"]
    import os

    assert os.environ["OPENAI_API_KEY"] == "sk-file"
    assert os.environ["GEMINI_API_KEY"] == "g key"
    assert os.environ["ANTHROPIC_API_KEY"] == "a-terminal"  # terminal wins
    assert "EMPTY_ONE" not in os.environ
    assert load_env(tmp_path / "missing.env") == []
