"""Allow running the Canopy workflow CLI via ``python -m workflows``."""

from workflows.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
