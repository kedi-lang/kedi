"""A scope that does not name a model keeps the model its enclosing scope chose."""

from pathlib import Path

import kedi
from kedi.api.state import _config_var
from tests.test_python_api import ApiAdapter


def test_inherited_instance_keeps_explicit_model(tmp_path: Path) -> None:
    adapter = ApiAdapter()
    kedi.configure(agent=adapter, model="explicit")
    path = tmp_path / "call.kedi"
    path.write_text(">> Give [answer].\n= <answer>")

    @kedi.bind(file=path)
    def bound() -> str: ...

    @kedi.query
    def query() -> str:
        """kedi
        >> Give [answer].
        = <answer>
        """

    with kedi.context(system="inner"):
        assert query() == bound() == "ok"
        with kedi.interactive() as session:
            session.execute(">> Give [answer].")
        with kedi.session():
            assert _config_var.get().profile.model == "explicit"
    assert adapter.models == ["explicit"] * 3
    with kedi.context(model=None):
        assert _config_var.get().profile.model is None
    with kedi.context(agent=ApiAdapter()), kedi.context(system="other"):
        assert _config_var.get().profile.model is None


def test_environment_model_survives_implicit_selection(monkeypatch) -> None:
    monkeypatch.setenv("KEDI_ADAPTER_MODEL", "A")
    kedi.configure()
    with kedi.context(system="inner"):
        assert _config_var.get().profile.model == "A"
