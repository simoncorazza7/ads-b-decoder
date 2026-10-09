"""Hypothesis profiles.

The default (100 examples per test) keeps `pytest` fast. Before ticking a
milestone, run the deep profile:

    pytest -q --hypothesis-profile=thorough
"""

from hypothesis import settings

settings.register_profile("thorough", max_examples=5000, deadline=None)
