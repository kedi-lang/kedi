"""Compatibility alias: this module is :mod:`kedi._interactive.session`."""

import sys

from kedi._interactive import session as _module

sys.modules[__name__] = _module
