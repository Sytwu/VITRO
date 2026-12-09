"""VITRO: 3D Gaussian ray tracing of objects sealed in transparent containers."""

import argparse

__version__ = "1.0.0"


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """--help of the scripts: the docstring as written, and each option's default."""

    def _get_help_string(self, action):
        text = action.help or ""
        if (
            action.option_strings
            and action.default not in (None, argparse.SUPPRESS, [])
            and action.default is not False
            and "default" not in text
        ):
            text += f" (default: {action.default})"
        return text
