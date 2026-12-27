# Contributing

Bug reports, questions and pull requests are welcome.

1. Install the development version: `pip install -e ".[dev]"`.
2. Keep each pull request to one topic and add a test for new behaviour.
3. Run `python -m pytest` before you submit.

If a change affects which picks are allowed, please describe how and include the output of `python scripts/evaluate.py` or of `pick-filter` on the example scenes before and after.

By contributing you agree that your contribution is released under the Apache License 2.0.
