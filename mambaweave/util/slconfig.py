# Adapted from LINEA for MambaWeave. See NOTICE for changes and attribution.
"""Load trusted Python configs using the LINEA/MMCV inheritance convention."""

import argparse
from copy import deepcopy
from pathlib import Path
from runpy import run_path


def _merge(base, overrides):
    for name, value in overrides.items():
        if isinstance(value, dict):
            if value.get('_delete_'):
                base[name] = {k: v for k, v in value.items() if k != '_delete_'}
            else:
                _merge(base.setdefault(name, {}), value)
        else:
            base[name] = value


class SLConfig(dict):
    """Settings are accessible through either cfg.name or cfg['name']."""

    @classmethod
    def fromfile(cls, filename):
        path = Path(filename).expanduser().resolve()
        if path.suffix != '.py':
            raise ValueError(f'Expected a Python config, got {path}')
        namespace = run_path(str(path))
        bases = namespace.pop('_base_', [])
        config = cls()
        for base in ([bases] if isinstance(bases, str) else bases):
            parent = cls.fromfile(path.parent / base)
            duplicate = config.keys() & parent.keys()
            if duplicate:
                raise KeyError(f'Duplicate settings in base configs: {sorted(duplicate)}')
            config.update(parent)
        _merge(config, {key: v for key, v in namespace.items() if not key.startswith('__')})
        return config

    def merge_from_dict(self, options):
        """Apply overrides such as weight_dict.loss_line=5 or lr_drop_list.0=60."""
        for key, value in options.items():
            parts = key.split('.')
            node = self
            for part in parts[:-1]:
                node = node[int(part)] if isinstance(node, list) else node.setdefault(part, {})
            last = parts[-1]
            if isinstance(node, list):
                node[int(last)] = value
            else:
                _merge(node, {last: value})

    def to_dict(self):
        return deepcopy(dict(self))

    @property
    def _cfg_dict(self):
        return self

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    __setattr__ = dict.__setitem__


def _parse_value(value):
    keywords = {'true': True, 'false': False, 'none': None, 'null': None}
    if value.lower() in keywords:
        return keywords[value.lower()]
    for convert in (int, float):
        try:
            return convert(value)
        except ValueError:
            pass
    return value


class DictAction(argparse.Action):
    """Parse one or more KEY=VALUE assignments, including comma-separated lists."""

    def __call__(self, parser, namespace, values, option_string=None):
        options = dict(getattr(namespace, self.dest, None) or {})
        for assignment in values:
            key, sep, raw = assignment.partition('=')
            if not sep or not all(key.split('.')):
                raise argparse.ArgumentError(self, f'Expected KEY=VALUE, got {assignment!r}')
            parsed = [_parse_value(item) for item in raw.split(',')]
            options[key] = parsed[0] if len(parsed) == 1 else parsed
        setattr(namespace, self.dest, options)
