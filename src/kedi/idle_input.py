"""Compatibility alias: this module is :mod:`kedi._interactive.input`."""

import sys

from kedi._interactive import input as _module

sys.modules[__name__] = _module
