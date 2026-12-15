"""Allow running the package via `python -m bio_tag_validator`."""

from bio_tag_validator.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
