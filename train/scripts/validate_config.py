#!/usr/bin/env python3
"""Fail on top-level keys that axolotl's schema (incl. enabled plugins) doesn't know.

axolotl silently drops unknown keys, so a typo or a key from a newer axolotl version
(e.g. `activation_checkpointing:` vs `gradient_checkpointing:`) would otherwise be a no-op.

  python scripts/validate_config.py $OUT/<run>/axolotl_config.yaml
"""

import sys

import yaml
from axolotl.integrations.base import PluginManager
from axolotl.integrations.config import merge_input_args


def main() -> None:
    cfg = yaml.safe_load(open(sys.argv[1]))
    plugin_manager = PluginManager.get_instance()
    for plugin in cfg.get("plugins") or []:
        plugin_manager.register(plugin)
    _, input_config = merge_input_args()

    known = set()
    for name, field in input_config.model_fields.items():
        known.update(a for a in (name, field.alias, field.validation_alias) if isinstance(a, str))
    unknown = sorted(set(cfg) - known)
    if unknown:
        sys.exit(f"Unknown axolotl config keys (would be silently ignored): {unknown}")
    print(f"config keys OK ({len(cfg)} keys)")


if __name__ == "__main__":
    main()
