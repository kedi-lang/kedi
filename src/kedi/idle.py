"""Compatibility alias: this module is :mod:`kedi._interactive.idle`."""

import sys

from kedi._interactive import idle as _module

sys.modules[__name__] = _module
