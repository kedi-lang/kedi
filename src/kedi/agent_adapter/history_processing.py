"""Compatibility alias: this module is :mod:`kedi.agent_adapter.history.processing`."""

import sys

from kedi.agent_adapter.history import processing as _module

sys.modules[__name__] = _module
