# Copyright (C) 2008 John Paulett (john -at- paulett.org)
# Copyright (C) 2009-2026 David Aguilar (davvid -at- gmail.com)
# All rights reserved.
#
# This software is licensed as described in the file COPYING, which
# you should have received as part of this distribution.
"""Regression tests for the ``classes_strict`` decode() option.

Without ``classes_strict=True``, ``classes=`` is additive only: a class
name that is not in the caller-supplied allowlist still falls back to an
unrestricted global import (see ``jsonpickle.util.loadclass``). That means
``decode(payload, classes=[Allowed], safe=True)`` does not actually limit
what can be constructed or called, and combined with a ``py/reduce`` tag
it allows an arbitrary globally-importable function to be invoked.
``classes_strict=True`` closes that gap for callers who want ``classes``
to behave as a real allowlist.
"""

import json
import unittest

import jsonpickle


class Allowed:
    """The only class the caller intends to allow."""

    pass


class NotAllowed:
    """A class the caller never listed; must stay unreachable."""

    pass


SENTINEL = {"called": False}


def mark_called():
    SENTINEL["called"] = True
    return "called"


class ClassesStrictTestCase(unittest.TestCase):
    def setUp(self):
        SENTINEL["called"] = False

    def test_classes_without_strict_is_additive_not_a_bug(self):
        # Documented, backwards-compatible behavior: classes= only adds
        # access, it is not restrictive by default.
        payload = json.dumps({"py/object": f"{__name__}.NotAllowed"})
        result = jsonpickle.decode(payload, classes=[Allowed], safe=True)
        self.assertIsInstance(result, NotAllowed)

    def test_classes_strict_blocks_object_outside_allowlist(self):
        payload = json.dumps({"py/object": f"{__name__}.NotAllowed"})
        result = jsonpickle.decode(
            payload, classes=[Allowed], classes_strict=True, safe=True
        )
        self.assertNotIsInstance(result, NotAllowed)

    def test_classes_strict_allows_listed_object(self):
        payload = json.dumps({"py/object": f"{__name__}.Allowed"})
        result = jsonpickle.decode(
            payload, classes=[Allowed], classes_strict=True, safe=True
        )
        self.assertIsInstance(result, Allowed)

    def test_classes_strict_blocks_reduce_function_outside_allowlist(self):
        payload = json.dumps(
            {
                "py/reduce": [
                    {"py/function": f"{__name__}.mark_called"},
                    {"py/tuple": []},
                ]
            }
        )
        jsonpickle.decode(payload, classes=[Allowed], classes_strict=True, safe=True)
        self.assertFalse(
            SENTINEL["called"],
            "classes_strict=True must not let py/reduce call an "
            "unregistered, globally-importable function",
        )

    def test_without_classes_strict_reduce_function_still_runs(self):
        # Same payload, strict mode off: this is the pre-existing (and
        # separately documented) behavior, kept to show the contrast.
        payload = json.dumps(
            {
                "py/reduce": [
                    {"py/function": f"{__name__}.mark_called"},
                    {"py/tuple": []},
                ]
            }
        )
        jsonpickle.decode(payload, classes=[Allowed], safe=True)
        self.assertTrue(SENTINEL["called"])


def suite():
    suite = unittest.TestSuite()
    suite.addTest(unittest.makeSuite(ClassesStrictTestCase))
    return suite


if __name__ == "__main__":
    unittest.main()
