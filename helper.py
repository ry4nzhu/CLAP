"""Shim: the vendored ReCogDrive agent imports ``helper`` from the
project root; the implementation lives in ``clap.helper``."""
from clap.helper import *  # noqa: F401,F403
from clap.helper import patch_internvl_forward  # noqa: F401
