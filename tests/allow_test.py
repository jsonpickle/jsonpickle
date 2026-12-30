# Copyright (C) 2008 John Paulett (john -at- paulett.org)
# Copyright (C) 2009-2026 David Aguilar (davvid -at- gmail.com)
# All rights reserved.
#
# This software is licensed as described in the file COPYING, which
# you should have received as part of this distribution.
"""Regression tests for the ``jsonpickle.Allow`` object.

Plain ``classes=`` is additive only: a class name that is not in the
caller-supplied allowlist still falls back to an unrestricted global
import (see ``jsonpickle.util.loadclass``). That means
``decode(payload, classes=[Allowed], safe=True)`` does not actually limit
what can be constructed or called, and combined with a ``py/reduce`` tag
it allows an arbitrary globally-importable function to be invoked.

``jsonpickle.Allow(...)`` closes that gap for callers who want a real
allowlist: only the classes/functions passed to it may be constructed or
called by ``decode()`` calls made through it. It is a plain, reusable
object (not a context manager): it holds no other state, so there is
nothing to clean up after use.
"""

import json
import unittest

import jsonpickle


class Allowed:
    """The only class the caller intends to allow."""


class NotAllowed:
    """A class the caller never listed; must stay unreachable."""


SENTINEL = {"called": False}


def mark_called():
    SENTINEL["called"] = True
    return "called"


class AllowTestCase(unittest.TestCase):
    def setUp(self):
        SENTINEL["called"] = False

    def test_classes_without_allow_is_additive_not_a_bug(self):
        # Documented, backwards-compatible behavior: plain classes= only
        # adds access, it is not restrictive by default.
        payload = json.dumps({"py/object": f"{__name__}.NotAllowed"})
        result = jsonpickle.decode(payload, classes=[Allowed], safe=True)
        self.assertIsInstance(result, NotAllowed)

    def test_allow_blocks_object_outside_allowlist(self):
        payload = json.dumps({"py/object": f"{__name__}.NotAllowed"})
        allow = jsonpickle.Allow(Allowed)
        result = allow.decode(payload)
        self.assertNotIsInstance(result, NotAllowed)

    def test_allow_permits_listed_object(self):
        payload = json.dumps({"py/object": f"{__name__}.Allowed"})
        allow = jsonpickle.Allow(Allowed)
        result = allow.decode(payload)
        self.assertIsInstance(result, Allowed)

    def test_allow_blocks_reduce_function_outside_allowlist(self):
        payload = json.dumps(
            {
                "py/reduce": [
                    {"py/function": f"{__name__}.mark_called"},
                    {"py/tuple": []},
                ]
            }
        )
        allow = jsonpickle.Allow(Allowed)
        allow.decode(payload)
        self.assertFalse(
            SENTINEL["called"],
            "Allow(...) must not let py/reduce call an unregistered, "
            "globally-importable function",
        )

    def test_without_allow_reduce_function_still_runs(self):
        # Same payload, no Allow(...): this is the pre-existing (and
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

    def test_allow_rejects_classes_kwarg(self):
        # classes= on Allow.decode() would leave two disconnected
        # allowlists, so it's rejected rather than silently merged or
        # silently ignored.
        payload = json.dumps({"py/object": f"{__name__}.Allowed"})
        allow = jsonpickle.Allow(Allowed)
        with self.assertRaises(ValueError):
            allow.decode(payload, classes=[NotAllowed])

    def test_allow_rejects_unsafe_kwarg(self):
        # safe=False enables the eval()-based py/repr path, which does
        # not consult the allowlist at all. Allowing it here would let a
        # caller silently bypass Allow(...)'s entire purpose with one
        # extra kwarg, so it's rejected instead.
        payload = json.dumps({"py/object": f"{__name__}.Allowed"})
        allow = jsonpickle.Allow(Allowed)
        with self.assertRaises(ValueError):
            allow.decode(payload, safe=False)

    def test_allow_instances_do_not_leak_into_each_other(self):
        # Each Allow() holds its own allowlist rather than a global/
        # module-level flag, so a second, narrower Allow() is unaffected
        # by an earlier, wider one.
        payload = json.dumps({"py/object": f"{__name__}.NotAllowed"})
        wide = jsonpickle.Allow(Allowed, NotAllowed)
        result = wide.decode(payload)
        self.assertIsInstance(result, NotAllowed)

        narrow = jsonpickle.Allow(Allowed)
        result = narrow.decode(payload)
        self.assertNotIsInstance(result, NotAllowed)

    def test_allow_instance_is_reusable(self):
        # An Allow() has no per-call state, so the same instance can be
        # reused indefinitely (e.g. as a module-level constant) rather
        # than needing to be scoped to a single call or block.
        allowed_payload = json.dumps({"py/object": f"{__name__}.Allowed"})
        not_allowed_payload = json.dumps({"py/object": f"{__name__}.NotAllowed"})
        allow = jsonpickle.Allow(Allowed)
        self.assertIsInstance(allow.decode(allowed_payload), Allowed)
        self.assertNotIsInstance(allow.decode(not_allowed_payload), NotAllowed)
        self.assertIsInstance(allow.decode(allowed_payload), Allowed)

    def test_allow_does_not_affect_plain_decode(self):
        # Constructing an Allow(...) must not change the behavior of
        # ordinary decode() calls made outside of it.
        payload = json.dumps({"py/object": f"{__name__}.NotAllowed"})
        jsonpickle.Allow(Allowed)
        result = jsonpickle.decode(payload, classes=[Allowed], safe=True)
        self.assertIsInstance(result, NotAllowed)


def suite():
    suite = unittest.TestSuite()
    suite.addTest(unittest.makeSuite(AllowTestCase))
    return suite


if __name__ == "__main__":
    unittest.main()
