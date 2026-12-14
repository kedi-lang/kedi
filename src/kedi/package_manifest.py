"""Compatibility alias: this module is :mod:`kedi.packages.manifest`."""

import sys

from kedi.packages import manifest as _module

sys.modules[__name__] = _module
