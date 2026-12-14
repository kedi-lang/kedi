"""Compatibility alias: this module is :mod:`kedi.errors.rendering`."""

import sys

from kedi.errors import rendering as _module

sys.modules[__name__] = _module
