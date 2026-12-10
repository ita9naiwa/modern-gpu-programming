# -*- coding: utf-8 -*-
"""pytest setup for exercises/.

test_solutions.py re-exports the test functions of the other test files. So if you run the whole folder
(`python -m pytest -q exercises`), the same function would be collected twice, once in its own file and once in test_solutions.py.
This hook drops the copy in test_solutions.py when the original item exists. If you run test_solutions.py alone,
the copy is the only item, so nothing is dropped.
"""


def pytest_collection_modifyitems(session, config, items):
    def key(item):
        fn = getattr(item, "function", None)
        return (getattr(fn, "__module__", None), getattr(fn, "__name__", item.name))

    original = {key(it) for it in items if it.fspath.basename != "test_solutions.py"}
    keep = []
    for it in items:
        fn = getattr(it, "function", None)
        if (it.fspath.basename == "test_solutions.py" and fn is not None
                and fn.__module__ != "test_solutions" and key(it) in original):
            continue
        keep.append(it)
    items[:] = keep
