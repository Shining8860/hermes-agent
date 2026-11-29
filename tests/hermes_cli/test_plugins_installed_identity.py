"""Installed directory identity is shared by CLI, loader and dependency selection."""
import json

import pytest

from hermes_cli import plugins_cmd
from hermes_cli.plugins_discovery import collect_directory_manifests, gate_manifest
from hermes_cli.agent_plugins import PLUGIN_SCHEMA_V1
from pm.workspace import selected_plugin_dir


@pytest.fixture
def installed(tmp_path, monkeypatch):
    home = tmp_path / 'home'
    (home / 'plugins').mkdir(parents=True)
    monkeypatch.setenv('HERMES_HOME', str(home))
    monkeypatch.setattr(plugins_cmd, '_toggle_plugin_toolset', lambda *a, **kw: None)
    monkeypatch.setattr(plugins_cmd, '_enable_consent', lambda *a, **kw: None)
    return home


@pytest.mark.parametrize('suffix', ['yaml', 'yml', 'json'])
@pytest.mark.parametrize('nested', [False, True])
@pytest.mark.parametrize('symlink', [False, True])
def test_installed_key_matches_loader_and_pm(installed, tmp_path, suffix, nested, symlink):
    directory = 'custom/probe' if nested else 'probe'
    source = tmp_path / 'source' if symlink else installed / 'plugins' / directory
    source.mkdir(parents=True)
    if suffix == 'json':
        (source / 'plugin.json').write_text(json.dumps({'$schema': PLUGIN_SCHEMA_V1, 'name': 'probe-manifest', 'version': '1.0.0'}))
    else:
        (source / f'plugin.{suffix}').write_text('name: probe-manifest\nversion: 1.0.0\n')
    (source / '__init__.py').write_text('def register(ctx): pass\n')
    target = installed / 'plugins' / directory
    if symlink:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(source, target_is_directory=True)
    row = next(e for e in plugins_cmd._discover_all_plugins() if e[0] == 'probe-manifest')
    manifest = next(m for m in collect_directory_manifests() if m.name == 'probe-manifest')
    # A native manifest is keyed by its installed directory; a portable package keeps the name it
    # declares and accepts its directory as an alias.
    key = 'probe-manifest' if (suffix == 'json' and not nested) else directory
    assert row[5] == manifest.key == key
    if suffix == 'json' and not nested:
        from hermes_cli.plugins_manifest import _portable_data_namespace
        assert manifest.data_namespace == _portable_data_namespace('probe-manifest')
    assert plugins_cmd._resolve_plugin_key(key) == key
    assert plugins_cmd._resolve_plugin_key('probe-manifest') == key
    assert plugins_cmd._resolve_plugin_key(directory) == key
    assert selected_plugin_dir(installed / 'plugins', directory) == target
    assert gate_manifest(manifest, set(), {key}).action == 'load'
    assert gate_manifest(manifest, set(), {directory}).action == 'load'


@pytest.mark.parametrize('enable', [True, False])
def test_activation_canonicalizes_both_lists_and_is_idempotent(installed, monkeypatch, enable):
    p = installed / 'plugins' / 'probe'
    p.mkdir()
    (p / 'plugin.yaml').write_text('name: probe-manifest\nversion: 1.0.0\n')
    enabled, disabled = {'probe', 'probe-manifest'}, {'probe-manifest'}
    calls = []
    monkeypatch.setattr(plugins_cmd, '_get_enabled_set', lambda: enabled)
    monkeypatch.setattr(plugins_cmd, '_get_disabled_set', lambda: disabled)
    monkeypatch.setattr(plugins_cmd, '_disabled_by_update', lambda *a: False)

    def persist(key, *, enable, aliases, **kw):
        plugins_cmd._apply_activation(enabled, disabled, key, aliases, enable=enable)
        calls.append(key)

    monkeypatch.setattr(plugins_cmd, '_set_plugin_enabled', persist)
    assert plugins_cmd._activate_key('probe', enable=enable)
    assert (enabled, disabled) == ({'probe'}, set()) if enable else (enabled, disabled) == (set(), {'probe'})
    assert not plugins_cmd._activate_key('probe', enable=enable)
    assert calls == ['probe']


def test_canonical_directory_wins_over_another_manifest_alias(installed):
    for directory, name in [('probe', 'own-name'), ('aaa', 'probe')]:
        p = installed / 'plugins' / directory
        p.mkdir()
        (p / 'plugin.yaml').write_text(f'name: {name}\nversion: 1.0.0\n')
    assert plugins_cmd._find_plugin_entry('probe')[4] == installed / 'plugins' / 'probe'


def test_cli_repairs_mixed_selection_without_another_alias(installed, monkeypatch):
    from hermes_cli.config import load_config, save_config
    from plugins.memory import _explicitly_disabled

    p = installed / 'plugins' / 'probe'
    p.mkdir()
    (p / 'plugin.yaml').write_text('name: probe-manifest\nversion: 1.0.0\n')
    cfg = load_config()
    cfg['plugins']['enabled'] = ['probe-manifest']
    cfg['plugins']['disabled'] = ['probe']
    save_config(cfg)

    def admit(enabled, disabled, **kw):
        cfg = load_config()
        cfg['plugins']['enabled'] = sorted(enabled)
        cfg['plugins']['disabled'] = sorted(disabled)
        save_config(cfg)

    monkeypatch.setattr('hermes_cli.plugins_admission.admit_plugin_set_change', admit)
    assert _explicitly_disabled('probe', p)
    plugins_cmd.cmd_enable('probe-manifest', allow_tool_override=False)
    cfg = load_config()['plugins']
    assert cfg['enabled'] == ['probe'] and cfg['disabled'] == []
    assert not _explicitly_disabled('probe', p)
    plugins_cmd.cmd_disable('probe')
    cfg = load_config()['plugins']
    assert cfg['enabled'] == [] and cfg['disabled'] == ['probe']


def _identity_plugins(home, identities):
    from hermes_cli.plugins_discovery import resolve_manifest_winners

    for key, name in identities.items():
        p = home / 'plugins' / key
        p.mkdir(parents=True)
        (p / 'plugin.yaml').write_text(f'name: {name}\nversion: 1.0.0\n')
        (p / '__init__.py').write_text('def register(ctx): pass\n')
    return resolve_manifest_winners([m for m in collect_directory_manifests() if m.source == 'user'])


@pytest.mark.parametrize('other', ['aaa', 'category/probe'])
@pytest.mark.parametrize('enable', [True, False])
@pytest.mark.parametrize('foreign_list', ['enabled', 'disabled'])
def test_canonical_selection_survives_foreign_alias_cleanup(installed, other, enable, foreign_list):
    winners = _identity_plugins(installed, {'probe': 'own-name', other: 'probe'})
    assert plugins_cmd._find_plugin_entry('probe')[5] == 'probe'
    assert [key for key, m in winners.items() if gate_manifest(m, set(), {'probe'}).action == 'load'] == ['probe']
    # A deny for the canonical plugin must not veto the other plugin either.
    assert gate_manifest(winners[other], {'probe'}, {other}).action == 'load'
    enabled = {'probe'} if foreign_list == 'enabled' else set()
    disabled = {'probe'} if foreign_list == 'disabled' else set()
    plugins_cmd._apply_activation(enabled, disabled, other, plugins_cmd._plugin_aliases(other), enable=enable)
    assert ('probe' in enabled, 'probe' in disabled) == (foreign_list == 'enabled', foreign_list == 'disabled')
    assert other in (enabled if enable else disabled)
    assert other not in (disabled if enable else enabled)


@pytest.mark.parametrize('identities, alias', [
    ({'first': 'same-manifest', 'second': 'same-manifest'}, 'same-manifest'),
    ({'first': 'probe', 'category/probe': 'other-name'}, 'probe'),
    ({'one/probe': 'first-name', 'two/probe': 'second-name'}, 'probe'),
])
def test_ambiguous_alias_is_not_guessed_or_normalized(installed, identities, alias):
    winners = _identity_plugins(installed, identities)
    assert plugins_cmd._find_plugin_entry(alias) is None
    assert not any(gate_manifest(m, set(), {alias}).action == 'load' for m in winners.values())
    for key, m in winners.items():
        # Ambiguous deny entries remain a veto until explicitly resolved, never a load grant.
        assert gate_manifest(m, {alias}, {key}).action != 'load'
        for enable in (True, False):
            enabled, disabled = {alias}, {alias}
            with pytest.raises(plugins_cmd.PluginOperationError, match='ambiguous'):
                plugins_cmd._apply_activation(enabled, disabled, key, plugins_cmd._plugin_aliases(key), enable=enable)
            assert (enabled, disabled) == ({alias}, {alias})


@pytest.mark.parametrize('enable', [True, False])
def test_mnemosyne_alias_mismatch_still_normalizes(installed, enable):
    winners = _identity_plugins(installed, {'mnemosyne': 'hermes-mnemosyne'})
    enabled, disabled = {'hermes-mnemosyne'}, {'mnemosyne'}
    assert plugins_cmd._find_plugin_entry('hermes-mnemosyne')[5] == 'mnemosyne'
    plugins_cmd._apply_activation(enabled, disabled, 'mnemosyne', plugins_cmd._plugin_aliases('mnemosyne'), enable=enable)
    assert (enabled, disabled) == (({'mnemosyne'}, set()) if enable else (set(), {'mnemosyne'}))
    assert (gate_manifest(winners['mnemosyne'], disabled, enabled).action == 'load') is enable


def test_runtime_loads_only_the_selected_canonical_plugin(installed, tmp_path, monkeypatch):
    """End-to-end loader check: enabling the canonical key must not import its alias owner."""
    from hermes_cli import plugins as plugins_mod
    from hermes_cli.plugins import PluginManager

    _identity_plugins(installed, {'probe': 'own-name', 'aaa': 'probe'})
    (installed / 'config.yaml').write_text('plugins:\n  enabled: [probe]\n  disabled: []\n')
    bundled = tmp_path / 'bundled'
    bundled.mkdir()
    monkeypatch.setattr(plugins_mod, 'get_bundled_plugins_dir', lambda: bundled)

    manager = PluginManager()
    manager.discover_and_load()

    assert manager._plugins['probe'].enabled is True
    assert manager._plugins['aaa'].enabled is False
    # And the CLI's own enable of the other plugin selects only that plugin at runtime.
    assert plugins_cmd._find_plugin_entry('aaa')[5] == 'aaa'


@pytest.mark.parametrize('identities, enabled, disabled, expected', [
    ({'probe': 'own-name', 'aaa': 'probe'}, ['probe'], [], ['probe']),
    ({'probe': 'own-name', 'aaa': 'probe'}, ['aaa'], ['probe'], ['aaa']),
    ({'first': 'shared', 'second': 'shared'}, ['shared'], [], []),
    ({'first': 'shared', 'second': 'shared'}, ['first'], ['shared'], []),
    ({'mnemosyne': 'hermes-mnemosyne'}, ['hermes-mnemosyne'], [], ['mnemosyne']),
])
def test_pm_and_status_keep_the_loaders_alias_precedence(installed, identities, enabled, disabled, expected):
    from hermes_cli.left_core_migration.homes import _plugins_listed
    from hermes_cli.plugin_identity import tree_identity
    from pm.plugins_state import _enabled_from_config

    winners = _identity_plugins(installed, identities)
    config = {'plugins': {'enabled': enabled, 'disabled': disabled}}
    import hermes_yaml as yaml
    (installed / 'config.yaml').write_text(yaml.safe_dump(config))
    selected = _enabled_from_config(config, installed / 'plugins')
    assert [tree.relative_to(installed / 'plugins').as_posix() for _, tree in selected if tree] == expected
    for key, manifest in winners.items():
        identity = tree_identity(installed / 'plugins', installed / 'plugins' / key)
        on, off = _plugins_listed(installed, identity)
        assert (on and not off) is (key in expected)
        assert (plugins_cmd._plugin_status(manifest.name, set(enabled), set(disabled), key=key,
                source='user', dir_path=manifest.path) == 'enabled') is (key in expected)
