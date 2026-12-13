"""HermesOps eager tools stay direct while sibling plugin tools remain deferred."""
import json
from types import SimpleNamespace

from tools import deferral
from tools.registry import registry


def test_missing_eager_setting_keeps_explicit_deferral(monkeypatch):
    name = "overlay_deferred_probe"
    definitions = [{"type": "function", "function": {"name": name}}]
    deferred = frozenset({name})
    config = SimpleNamespace(effective_defer_tools=deferred, enabled="off", threshold_pct=10)
    monkeypatch.setattr(deferral, "load_config_readonly", lambda: config)
    assert deferral.is_deferrable_tool_name(name, deferred)
    assert deferral.classify_tools(definitions, deferred) == ([], definitions)
    monkeypatch.setattr(deferral, "load_config", lambda: config)
    assert deferral.assemble_tool_defs(definitions).deferred_count == 1


def test_eager_config_controls_surface_catalog_and_bridge(monkeypatch):
    names = ("mnemosyne_remember", "mnemosyne_recall", "overlay_deferred_probe")
    definitions = []
    for name in names:
        schema = {"name": name, "description": name,
                  "parameters": {"type": "object", "properties": {}}}
        registry.register(name=name, toolset="overlay-memory-probe", schema=schema,
                          handler=lambda args, **kw: "{}")
        definitions.append({"type": "function", "function": schema})
    try:
        config = deferral.ToolSearchConfig.from_raw({"eager": list(names[:2])})
        monkeypatch.setattr(deferral, "load_config_readonly", lambda: config)
        assembled = deferral.assemble_tool_defs(definitions, config=config)
        visible = {td["function"]["name"] for td in assembled.tool_defs}
        assert set(names[:2]) <= visible
        assert names[2] not in visible
        assert deferral.BRIDGE_TOOL_NAMES <= visible
        assert deferral.scoped_deferrable_names(definitions) == {names[2]}
        found = json.loads(deferral.dispatch_tool_search({"queries": ["mnemosyne"]},
                                                         current_tool_defs=definitions))
        assert not set(names[:2]) & found["tools"].keys()
        _, _, error = deferral.resolve_underlying_call({"calls": [{"name": names[0], "arguments": {}}]})
        assert error is not None and "directly-listed" in error
        # An explicit assembly config must win over the config loader's default.
        monkeypatch.setattr(deferral, "load_config_readonly", lambda: deferral.ToolSearchConfig.from_raw(None))
        direct = deferral.assemble_tool_defs(definitions, config=config)
        assert set(names[:2]) <= {td["function"]["name"] for td in direct.tool_defs}
    finally:
        for name in names:
            registry.deregister(name)
