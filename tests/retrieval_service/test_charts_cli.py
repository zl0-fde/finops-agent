"""Without the optional packages the command says what to install, before anything is read."""

import pytest

from finops_agent.retrieval_service import charts_cli


def test_reading_without_the_charts_extra_says_what_to_install(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("FINOPS_STORE_URL", str(tmp_path / "finops.db"))
    monkeypatch.setattr(charts_cli, "find_spec", lambda name: None)
    command = ["read", str(tmp_path / "a.pdf"), "--document-id", "POL-X", "--version", "1.0"]
    with pytest.raises(SystemExit) as stopped:
        charts_cli.main(command)
    assert stopped.value.code == 2 and ".[charts]" in capsys.readouterr().err
