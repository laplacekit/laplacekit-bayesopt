"""Run the quartodoc CLI with this repo's parser options.

A `Returns:` or `Yields:` section here is one value whose text wraps over
several lines. Griffe's default reads each line as its own value, one table row
each, and quartodoc has no setting for it, so the option goes into its defaults
table.
"""

import quartodoc.parsers
from quartodoc.__main__ import cli

if __name__ == "__main__":
    quartodoc.parsers.DEFAULT_OPTIONS["google"] = {
        "returns_multiple_items": False
    }
    cli()
