"""Compatibility alias: this module is :mod:`kedi.packages.registry`."""

import sys

from kedi.packages import registry as _module

sys.modules[__name__] = _module
