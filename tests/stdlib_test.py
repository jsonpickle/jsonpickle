"""Test miscellaneous objects from the standard library"""

import types
import uuid

import jsonpickle


def test_random_uuid():
    u = uuid.uuid4()
    encoded = jsonpickle.encode(u)
    decoded = jsonpickle.decode(encoded)

    expect = u.hex
    actual = decoded.hex
    assert expect == actual


def test_known_uuid():
    expect = "28b56adbd18f44e2a5556bba2f23e6f6"
    exemplar = uuid.UUID(expect)
    encoded = jsonpickle.encode(exemplar)
    decoded = jsonpickle.decode(encoded)

    actual = decoded.hex
    assert expect == actual


def test_bytestream():
    expect = (
        b"\x89HDF\r\n\x1a\n\x00\x00\x00\x00\x00\x08\x08\x00"
        b"\x04\x00\x10\x00\x00\x00\x00\x00\x00\x00\x00\x00"
        b"\x00\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xffh"
        b"\x848\x00\x00\x00\x00\x00\xff\xff\xff\xff\xff\xff"
        b"\xff\xff\x00\x00\x00\x00\x00\x00\x00\x00`\x00\x00"
        b"\x00\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00"
        b"\x00\x88\x00\x00\x00\x00\x00\x00\x00\xa8\x02\x00"
        b"\x00\x00\x00\x00\x00\x01\x00\x01\x00"
    )
    encoded = jsonpickle.encode(expect)
    actual = jsonpickle.decode(encoded)
    assert expect == actual


def test_mappingproxy_roundtrip():
    expect = types.MappingProxyType({"a": 1})
    encoded = jsonpickle.encode(expect)
    actual = jsonpickle.decode(encoded)

    assert isinstance(actual, types.MappingProxyType)
    assert dict(actual) == dict(expect)


def test_mappingproxy_shared_reference():
    proxy = types.MappingProxyType({"a": 1})
    decoded = jsonpickle.decode(jsonpickle.encode([proxy, proxy]))

    assert decoded[0] is decoded[1]
    assert dict(decoded[0]) == {"a": 1}


def test_mappingproxy_self_reference():
    base = {}
    proxy = types.MappingProxyType(base)
    base["self"] = proxy
    actual = jsonpickle.decode(jsonpickle.encode(proxy))

    assert isinstance(actual, types.MappingProxyType)
    assert actual["self"] is actual


def test_mappingproxy_unpicklable_false():
    proxy = types.MappingProxyType({"a": 1})
    encoded = jsonpickle.encode([proxy, proxy], unpicklable=False)

    assert jsonpickle.decode(encoded) == [{"a": 1}, {"a": 1}]
