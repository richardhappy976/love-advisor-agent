from src.utils import settings
from src.utils import opt_config


def test_native_api_listens_on_loopback_by_default(monkeypatch):
    monkeypatch.delenv("HOST", raising=False)
    settings.get_settings.cache_clear()
    try:
        assert settings.get_settings().host == "127.0.0.1"
        assert settings.get_settings().ui_host == "127.0.0.1"
    finally:
        settings.get_settings.cache_clear()


def test_web_search_requires_explicit_opt_in(monkeypatch, tmp_path):
    from src.agents.research_agent import ResearchAgent

    config_path = tmp_path / "optimization_config.yaml"
    monkeypatch.setattr(opt_config, "CONFIG_PATH", config_path)
    opt_config.get_opt_config.cache_clear()
    try:
        assert ResearchAgent().web_search_enabled is False
        config_path.write_text("agent:\n  web_search_enabled: true\n", encoding="utf-8")
        opt_config.get_opt_config.cache_clear()
        assert ResearchAgent().web_search_enabled is True
    finally:
        opt_config.get_opt_config.cache_clear()

