"""Entry point for python -m price_predictor."""

import sys

from price_predictor.infrastructure.command_line import main

if __name__ == "__main__":
    sys.exit(main())
