"""``python -m AOTaccess.release`` runs the ``aot-release`` command."""

import sys

from AOTaccess.release.cli import main

if __name__ == "__main__":
    sys.exit(main())
