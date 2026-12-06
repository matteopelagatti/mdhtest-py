"""The examples in the docstrings run, each in under 5 seconds."""

from __future__ import annotations

import doctest
import time

import pytest

import mdhtest
from mdhtest import api, datasets

FUNCS = [getattr(api, n) for n in api.__all__] + [datasets.load_eustockmarkets]


@pytest.mark.parametrize("func", FUNCS, ids=lambda f: f.__name__)
def test_docstring_example(func):
    finder = doctest.DocTestFinder(recurse=False)
    tests = finder.find(func, globs={"mdhtest": mdhtest})
    assert tests and tests[0].examples, f"{func.__name__} has no example"
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE)
    t0 = time.perf_counter()
    for t in tests:
        runner.run(t)
    elapsed = time.perf_counter() - t0
    assert runner.failures == 0
    assert elapsed < 5.0, f"{func.__name__}: example took {elapsed:.1f} s"


def test_every_public_function_has_a_numpydoc_docstring():
    for f in FUNCS:
        doc = f.__doc__ or ""
        sections = ("Parameters", "Returns", "Examples") if f.__code__.co_argcount else (
            "Returns", "Examples")
        for section in sections:
            assert section in doc, (f.__name__, section)
