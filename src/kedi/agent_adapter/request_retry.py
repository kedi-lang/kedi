"""Compatibility alias: this module is :mod:`kedi.agent_adapter.request.retry`."""

import sys

from kedi.agent_adapter.request import retry as _module

sys.modules[__name__] = _module
