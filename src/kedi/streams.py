"""Compatibility alias: this module is :mod:`kedi.realtime.streams`."""

import sys

from kedi.realtime import streams as _module

sys.modules[__name__] = _module
