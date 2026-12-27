import datetime
import json
import sys
import types
import warnings
import zlib

import pytest

try:
    import numpy as np
    import numpy.testing as npt
    from numpy.testing import assert_equal
except ImportError:
    pytest.skip("numpy is not available", allow_module_level=True)

import jsonpickle
import jsonpickle.ext.numpy
from jsonpickle import handlers

SUBARRAY_DTYPES = {
    "1d": [("a", "<i8"), ("b", "<u4", (3,))],
    "2d": [("m", "<f8", (2, 2))],
    "nested struct": [("a", "i2"), ("s", [("x", "i4"), ("y", "f4", (2,))], (2,))],
    # the layout sklearn >= 1.10 uses for decision tree nodes
    "aligned": np.dtype(
        [("left", "<i8"), ("bits", "<u4", (8,)), ("flag", "u1")], align=True
    ),
}


@pytest.fixture(scope="module", autouse=True)
def numpy_extension():
    """Initialize the numpy extension for this test module"""
    jsonpickle.ext.numpy.register_handlers(ndarray_mode="warn")
    yield  # control to the test function.
    jsonpickle.ext.numpy.unregister_handlers()


def roundtrip(obj):
    return jsonpickle.decode(jsonpickle.encode(obj))


def test_dtype_roundtrip():
    dtypes = [
        np.int_,
        np.int32,
        np.float64,
        np.complex128,
        np.str_,
        np.object_,
        np.dtype(np.void),
        np.dtype(np.int32),
        np.dtype(np.float32),
        np.dtype("f4,i4,f2,i1"),
        np.dtype([("f0", "f4", (2,)), ("f1", "i4", (2,))]),
        np.dtype("i4", align=True),
        np.dtype("M8[7D]"),
        np.dtype(
            {
                "names": ["f0", "f1", "f2"],
                "formats": ["<u4", "<u2", "<u2"],
                "offsets": [0, 0, 2],
            },
            align=True,
        ),
        np.dtype([("f0", "i4"), ("f2", "i1")]),
        np.dtype(
            [
                (
                    "top",
                    [
                        ("tiles", (">f4", (64, 64)), (1,)),
                        ("rtile", ">f4", (64, 36)),
                    ],
                    (3,),
                ),
                (
                    "bottom",
                    [
                        ("bleft", (">f4", (8, 64)), (1,)),
                        ("bright", ">f4", (8, 36)),
                    ],
                ),
            ]
        ),
    ]

    for dtype in dtypes:
        encoded = jsonpickle.encode(dtype)
        decoded = jsonpickle.decode(encoded)
        assert dtype == decoded


def test_generic_roundtrip():
    values = [
        np.int_(1),
        np.int32(-2),
        np.float64(2.5),
        np.nan,
        -np.inf,
        np.inf,
        np.datetime64("2014-01-01"),
        np.str_("foo"),
        np.object_({"a": "b"}),
        np.complex128(1 - 2j),
    ]
    for value in values:
        decoded = roundtrip(value)
        assert_equal(decoded, value)
        assert isinstance(decoded, type(value))


def test_ndarray_roundtrip():
    arrays = [
        np.random.random((10, 20)),
        np.array([[True, False, True]]),
        np.array(["foo", "bar"]),
        np.array([b"baz"]),
        np.array(["2010", "NaT", "2030"]).astype("M"),
        np.rec.array(b"abcdefg" * 100, formats="i2,S3,i4", shape=3),
        np.rec.array(
            [
                (1, 11, "a"),
                (2, 22, "b"),
                (3, 33, "c"),
                (4, 44, "d"),
                (5, 55, "ex"),
                (6, 66, "f"),
                (7, 77, "g"),
            ],
            formats="u1,f4,S1",
        ),
        np.array(["1960-03-12", datetime.date(1960, 3, 12)], dtype="M8[D]"),
        np.array([0, 1, -1, np.inf, -np.inf, np.nan], dtype="f2"),
    ]

    arrays.extend(
        [
            np.rec.array(
                [("NGC1001", 11), ("NGC1002", 1.0), ("NGC1003", 1.0)],
                dtype=[("target", "S20"), ("V_mag", "f4")],
            )
        ]
    )
    for array in arrays:
        decoded = roundtrip(array)
        assert_equal(decoded, array)
        assert decoded.dtype == array.dtype


def test_shapes_containing_zeroes():
    """Test shapes which cannot be represented as nested lists"""
    expect = np.eye(3)[3:]
    actual = roundtrip(expect)
    npt.assert_array_equal(expect, actual)


def test_accuracy():
    """Test the accuracy of the string representation"""
    expect = np.random.randn(3, 3)
    actual = roundtrip(expect)
    npt.assert_array_equal(expect, actual)


def test_b64():
    """Test the binary encoding"""
    # Array of substantial size is stored as b64.
    expect = np.random.rand(10, 10)
    actual = roundtrip(expect)
    npt.assert_array_equal(expect, actual)


def test_b64_non_contiguous():
    """Test the binary encoding of an array that is neither C nor F contiguous"""
    handler = jsonpickle.ext.numpy.NumpyNDArrayHandlerBinary()
    handlers.registry.unregister(np.ndarray)
    handlers.registry.register(np.ndarray, handler, base=True)
    try:
        expect = np.arange(120).reshape((10, 12))[::2, ::3]
        actual = roundtrip(expect)
        npt.assert_array_equal(expect, actual)
        expect = np.asfortranarray(np.arange(120).reshape((10, 12)))
        actual = roundtrip(expect)
        npt.assert_array_equal(expect, actual)
    finally:
        jsonpickle.ext.numpy.register_handlers(ndarray_mode="warn")


def test_views():
    """Test views under serialization"""
    rng = np.arange(20)  # a range of an array
    view = rng[10:]  # a view referencing a portion of an array
    data = [rng, view]

    actual = roundtrip(data)
    actual[0][15] = -1
    assert actual[1][5] == -1


def test_strides():
    """Test non-standard strides and offsets"""
    arr = np.eye(3)
    view = arr[1:, 1:]
    assert view.base is arr

    data = [arr, view]
    actual = roundtrip(data)

    # test that the deserialized arrays indeed view the same memory
    new_arr, new_view = actual
    new_arr[1, 2] = -1
    assert new_view[0, 1] == -1
    assert new_view.base is new_arr


def test_shared_base_after_referenced_object():
    """Regression test for #449.

    When an object flattened earlier registers a py/id reference that is
    not mirrored during restore (e.g. a masked array, whose decorative
    values were previously flattened through the pickler context), the id
    counters used by encode and decode drift apart. A later view stored as a
    py/id reference to a shared base then resolves to the wrong object and
    raises a strides-incompatible ValueError.
    """
    masked = np.ma.MaskedArray(np.array([1, 3], dtype=np.int64), mask=[False, False])
    base = np.arange(100, dtype=np.float64)
    # Two non-contiguous views sharing base. The second is stored as a
    # py/id reference to the base emitted by the first.
    view1 = base[0::50]
    view2 = base[1::50]
    assert view1.base is base and view2.base is base

    data = {"masked": masked, "view1": view1, "view2": view2}
    actual = roundtrip(data)

    npt.assert_array_equal(actual["masked"], masked)
    npt.assert_array_equal(actual["view1"], view1)
    npt.assert_array_equal(actual["view2"], view2)


def test_weird_arrays():
    """Test references to arrays that do not effectively own their memory"""
    base = np.arange(9)
    a = np.lib.stride_tricks.as_strided(base, shape=(9,), strides=(1,))
    b = a[5:]

    # this is kinda fishy; a has overlapping memory, _a does not
    warn_count = 1
    with warnings.catch_warnings(record=True) as w:
        _a = roundtrip(a)
        assert len(w) == warn_count
        npt.assert_array_equal(a, _a)

    # this also requires a deepcopy to work
    with warnings.catch_warnings(record=True) as w:
        _a, _b = roundtrip([a, b])
        assert len(w) == warn_count
        npt.assert_array_equal(a, _a)
        npt.assert_array_equal(b, _b)


def test_transpose():
    """test handling of non-c-contiguous memory layout"""
    # simple case; view a c-contiguous array
    a = np.arange(9).reshape(3, 3)
    b = a[1:, 1:]
    assert b.base is a.base
    _a, _b = roundtrip([a, b])
    assert _b.base is _a.base
    npt.assert_array_equal(a, _a)
    npt.assert_array_equal(b, _b)

    # a and b both view the same contiguous array
    a = np.arange(9).reshape(3, 3).T
    b = a[1:, 1:]
    assert b.base is a.base
    _a, _b = roundtrip([a, b])
    assert _b.base is _a.base
    npt.assert_array_equal(a, _a)
    npt.assert_array_equal(b, _b)

    # view an f-contiguous array
    a = np.asfortranarray(np.arange(9).reshape(3, 3))
    b = a[1:, 1:]
    assert b.base is a
    _a, _b = roundtrip([a, b])
    assert _b.base is _a
    npt.assert_array_equal(a, _a)
    npt.assert_array_equal(b, _b)

    # now a.data.contiguous is False; we have to make a deepcopy to make
    # this work. note that this is a pretty contrived example though!
    base = np.arange(8).reshape(2, 2, 2).copy()
    a = np.lib.stride_tricks.as_strided(
        base,
        shape=base.shape,
        strides=(base.strides[0], base.strides[2], base.strides[1]),
    )
    b = a[1:, 1:]
    assert b.base is a

    warn_count = 1
    with warnings.catch_warnings(record=True) as w:
        _a, _b = roundtrip([a, b])
        assert len(w) == warn_count
        npt.assert_array_equal(a, _a)
        npt.assert_array_equal(b, _b)


@pytest.mark.parametrize("order", ["C", "F"])
def test_array_order_base(order):
    """Test base arrays and their views in C and Fortran order."""
    a = np.array(np.arange(100).reshape((10, 10)), order=order)
    _a = roundtrip(a)
    npt.assert_array_equal(a, _a)
    assert _a.flags.c_contiguous == a.flags.c_contiguous
    assert _a.flags.f_contiguous == a.flags.f_contiguous
    # views store strides relative to the base, so its layout must survive
    _a, _b = roundtrip([a, a[:, 1:3]])
    npt.assert_array_equal(a[:, 1:3], _b)


def test_buffer():
    """test behavior with memoryviews which are not ndarrays"""
    bstring = b"abcdefgh"
    a = np.frombuffer(bstring, dtype=np.byte)
    warn_count = 1
    with warnings.catch_warnings(record=True) as w:
        _a = roundtrip(a)
        npt.assert_array_equal(a, _a)
        assert len(w) == warn_count


def b64(raw, compress=False):
    return jsonpickle.util.b64encode(zlib.compress(raw) if compress else raw)


@pytest.mark.parametrize(
    "data",
    [
        # binary data read as a structured dtype holding object pointers
        {"dtype": "[('a', 'O')]", "values": b64(bytes(8), True), "shape": [1]},
        # a view reading object pointers from a bytes base
        {"dtype": "|O", "base": {"py/b64": b64(bytes(8))}, "shape": [1]},
        # a view starting before its base
        {"dtype": "|u1", "base": {"py/b64": b64(bytes(8))}, "shape": [8], "offset": -1},
    ],
)
def test_crafted_arrays_cannot_read_raw_memory(data):
    string = json.dumps({"py/object": "numpy.ndarray", **data})
    with pytest.raises(ValueError, match="Cannot (read|view) numpy dtype"):
        jsonpickle.decode(string)


# object array views as jsonpickle 4.1.1 wrote them, by reference to their base
OBJECT_BASE = '{"py/object": "numpy.ndarray", "dtype": "object", "values": %s}'
OBJECT_VIEW = (
    '{"py/object": "numpy.ndarray", "base": {"py/id": 1}, "dtype": "object", %s}'
)
FLAT = '["a", "b", "c", "d", "e", "f"]'
GRID = '[["00", "01", "02", "03"], ["10", "11", "12", "13"], ["20", "21", "22", "23"]]'


@pytest.mark.parametrize(
    "values, view, expect",
    [
        (FLAT, '"offset": 8, "strides": [16], "shape": [3]', lambda a: a[1::2]),
        (FLAT, '"offset": 40, "strides": [-8], "shape": [6]', lambda a: a[::-1]),
        (
            GRID,
            '"offset": 32, "strides": [32, 16], "shape": [2, 2]',
            lambda a: a[1:, ::2],
        ),
        (GRID, '"strides": [8, 32], "shape": [4, 3]', lambda a: a.T),
        (FLAT, '"offset": 16, "shape": [2]', lambda a: a[2:4]),
    ],
)
def test_object_array_views_from_older_versions(values, view, expect):
    """Views of object arrays are copied out of their base by index"""
    string = f"[{OBJECT_BASE % values}, {OBJECT_VIEW % view}]"
    base, actual = jsonpickle.decode(string)
    assert actual.tolist() == expect(base).tolist()
    # the elements are the base's objects, not copies of them
    assert all(a is b for a, b in zip(actual.flat, expect(base).flat))


@pytest.mark.parametrize(
    "view, error",
    [
        ('"offset": 4, "shape": [1]', ValueError),  # between two pointers
        ('"offset": 48, "shape": [1]', IndexError),  # past the end of the base
        ('"offset": 8, "strides": [-16], "shape": [2]', ValueError),  # before the base
    ],
)
def test_crafted_object_array_views_are_rejected(view, error):
    string = f"[{OBJECT_BASE % FLAT}, {OBJECT_VIEW % view}]"
    with pytest.raises(error):
        jsonpickle.decode(string)


def test_object_arrays_are_stored_by_value():
    """
    Arrays holding objects should never store pointers,
    either as binary data or as views.
    """
    records = np.empty(30, dtype=[("i", "i8"), ("o", object)])
    records["i"] = range(30)
    records["o"] = [str(i) for i in range(30)]
    objects = np.array([[i] for i in range(30)] + [None], dtype=object)[:-1]
    for expect in (records, records[1:], objects, objects[::2]):
        actual = roundtrip(expect)
        assert actual.dtype == expect.dtype
        assert actual.tolist() == expect.tolist()


def test_as_strided():
    """Test the result of as_strided()

    as_strided() returns an object that implements the array interface but
    is not an ndarray.

    """
    warn_count = 1
    a = np.arange(10)
    b = np.lib.stride_tricks.as_strided(a, shape=(5,), strides=(a.dtype.itemsize * 2,))
    data = [a, b]

    with warnings.catch_warnings(record=True) as w:
        # as_strided returns a DummyArray object, which we can not
        # currently serialize correctly FIXME: would be neat to add
        # support for all objects implementing the __array_interface__
        _data = roundtrip(data)
        assert len(w) == warn_count

    # as we were warned, deserialized result is no longer a view
    _data[0][0] = -1
    assert _data[1][0] == 0


def test_immutable():
    """test that immutability flag is copied correctly"""
    a = np.arange(10)
    a.flags.writeable = False
    _a = roundtrip(a)
    with pytest.raises(ValueError):
        _a[0] = 0


def test_byteorder():
    """Test the byteorder for text and binary encodings"""
    # small arr is stored as text
    a = np.arange(10)
    av = a.view(a.dtype.newbyteorder())
    b = a[:]
    bv = b.view(b.dtype.newbyteorder())
    _av, _bv = roundtrip([av, bv])
    npt.assert_array_equal(av, _av)
    npt.assert_array_equal(bv, _bv)

    # bigger arr is stored as binary
    a = np.arange(100)
    av = a.view(a.dtype.newbyteorder())
    b = a[:]
    bv = b.view(b.dtype.newbyteorder())
    _av, _bv = roundtrip([av, bv])
    npt.assert_array_equal(av, _av)
    npt.assert_array_equal(bv, _bv)


def test_byteorder_of_views():
    """Test views whose byteorder differs from native or from their base"""
    swapped_dtype = np.dtype(np.int64).newbyteorder()
    # base stored as binary keeps its non-native byteorder
    swapped = np.arange(100).astype(swapped_dtype)
    swapped_views = [swapped, swapped[10:50], swapped.view(np.int64)]
    # base stored as text comes back native
    small = np.arange(10).astype(swapped_dtype)
    small_views = [small, small[2:6], small.view(np.int64)]
    # base without a byteorder
    bytes_arr = np.arange(64, dtype=np.uint8)
    bytes_views = [bytes_arr, bytes_arr.view(np.int64), bytes_arr.view(swapped_dtype)]
    for data in (swapped_views, small_views, bytes_views):
        for expect, actual in zip(data, roundtrip(data)):
            npt.assert_array_equal(expect, actual)


def test_zero_dimensional_array():
    expect = np.array(0.0, dtype="float64")
    actual = jsonpickle.decode(jsonpickle.encode(expect))
    npt.assert_array_equal(expect, actual)


def test_nested_data_list_of_dict_with_list_keys():
    """Ensure we can handle numpy arrays within a nested structure"""
    expect = [{"key": [np.array(0)]}]
    actual = roundtrip(expect)
    npt.assert_array_equal(expect[0]["key"][0], actual[0]["key"][0])

    expect = [{"key": [np.array([1.0])]}]
    actual = roundtrip(expect)
    npt.assert_array_equal(expect[0]["key"][0], actual[0]["key"][0])


def test_size_threshold_None():
    handler = jsonpickle.ext.numpy.NumpyNDArrayHandlerView(size_threshold=None)
    handlers.registry.unregister(np.ndarray)
    handlers.registry.register(np.ndarray, handler, base=True)
    expect = np.array([0, 1])
    actual = roundtrip(expect)
    npt.assert_array_equal(expect, actual)


def test_ndarray_dtype_object():
    a = np.array(["F" + str(i) for i in range(30)], dtype=object)
    buf = jsonpickle.encode(a)
    # This is critical for reproducing the numpy segfault issue when
    # restoring ndarray of dtype object.
    del a
    expect = np.array(["F" + str(i) for i in range(30)], dtype=object)
    actual = jsonpickle.decode(buf)
    npt.assert_array_equal(expect, actual)


@pytest.mark.parametrize("size", [2, 30])
def test_ndarray_dtype_object_sequence_elements(size):
    """Object arrays holding lists keep their shape"""
    expect = np.empty((size, 2), dtype=object)
    for i in range(size):
        expect[i, 0] = [i, i + 1]
        expect[i, 1] = [i, i + 2]
    actual = roundtrip(expect)
    assert actual.shape == expect.shape
    assert actual.tolist() == expect.tolist()
    assert roundtrip(np.asfortranarray(expect)).flags.f_contiguous


def test_np_random():
    """Ensure random.random() arrays can be serialized"""
    obj = np.random.random(100)
    encoded = jsonpickle.encode(obj)
    clone = jsonpickle.decode(encoded)
    assert 100 == len(clone)
    for idx, (expect, actual) in enumerate(zip(obj, clone)):
        assert expect == actual


def test_np_poly1d():
    # issue 391, test poly1d roundtrip
    obj = np.poly1d([1, 2, 3])
    assert obj == jsonpickle.decode(jsonpickle.encode(obj))


TIME_UNITS = ("Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as")


def assert_scalar_roundtrip(obj):
    """A numpy scalar must come back with its dtype intact.

    Comparing datetime64/timedelta64 with == is not enough: numpy compares
    those across units, so a lost unit still compares equal.
    """
    decoded = roundtrip(obj)
    assert isinstance(decoded, np.generic), f"{type(decoded)} is not a scalar"
    assert decoded.dtype == obj.dtype, f"{obj.dtype} became {decoded.dtype}"
    assert_equal(decoded, obj)
    return decoded


def test_np_datetime64_units():
    """Ensure that we can roundtrip a numpy datetime64 with varying precisions"""
    for unit in TIME_UNITS:
        # int64 attoseconds only spans ~9.2s either side of the epoch, so the
        # stamp has to stay close to it to convert into ps/fs/as without
        # overflowing.
        stamp = np.datetime64("1970-01-01T00:00:01.789123456")
        assert_scalar_roundtrip(stamp.astype(f"datetime64[{unit}]"))
        assert_scalar_roundtrip(np.datetime64("NaT", unit))
    assert_scalar_roundtrip(np.datetime64("NaT"))


def test_np_datetime64_outside_datetime_range():
    """Dates outside the range of datetime.datetime flatten to a bare int,
    which cannot be restored without the declared unit"""
    # ns has ~584 years of int64 range, entirely inside datetime's, so no
    # date outside it can be expressed in ns.
    for unit in ("Y", "M", "W", "D", "h", "m", "s", "ms", "us"):
        assert_scalar_roundtrip(
            np.datetime64("30000-01-01").astype(f"datetime64[{unit}]")
        )


def test_np_timedelta64_units():
    """Ensure that we can roundtrip a numpy timedelta64 with varying precisions"""
    for unit in TIME_UNITS:
        assert_scalar_roundtrip(np.timedelta64(7, unit))
        assert_scalar_roundtrip(np.timedelta64(10**15, unit))
        assert_scalar_roundtrip(np.timedelta64("NaT", unit))
    assert_scalar_roundtrip(np.timedelta64(5))
    assert_scalar_roundtrip(np.timedelta64("NaT"))


def test_np_structured_scalar_roundtrip():
    """A structured scalar carries its field layout in the dtype, not the value"""
    dtype = [("a", "i4"), ("b", "f8"), ("c", "S3")]
    decoded = assert_scalar_roundtrip(np.array([(1, 2.5, b"xy")], dtype=dtype)[0])
    assert decoded["a"] == 1
    assert decoded["c"] == b"xy"


def fill_fields(arr):
    if arr.dtype.names:
        for name in arr.dtype.names:
            fill_fields(arr[name])
    else:
        arr[...] = (np.arange(arr.size) % 100).reshape(arr.shape)


@pytest.mark.parametrize("dtype", SUBARRAY_DTYPES.values(), ids=SUBARRAY_DTYPES)
@pytest.mark.parametrize("size", [3, 30])
def test_structured_array_with_subarray_field(dtype, size):
    """tolist() leaves subarray fields as ndarrays, which we still
    need to roundtrip when the array is stored as text"""
    expect = np.zeros(size, dtype=dtype)
    fill_fields(expect)
    actual = roundtrip(expect)
    assert actual.dtype == expect.dtype
    npt.assert_array_equal(actual, expect)

    view = roundtrip(expect[1:])
    assert view.dtype == expect.dtype
    npt.assert_array_equal(view, expect[1:])


def test_structured_array_object_field_beside_subarray_field():
    """Values held in an object field are encoded as themselves, not
    converted like the subarray fields next to them"""
    expect = np.empty(2, dtype=[("b", "u4", (2,)), ("o", object)])
    expect["b"] = [[1, 2], [3, 4]]
    expect[0]["o"] = np.arange(3)
    expect[1]["o"] = datetime.date(2026, 1, 2)
    actual = roundtrip(expect)
    npt.assert_array_equal(actual["b"], expect["b"])
    assert isinstance(actual[0]["o"], np.ndarray)
    npt.assert_array_equal(actual[0]["o"], expect[0]["o"])
    assert actual[1]["o"] == expect[1]["o"]


def test_np_extended_precision_scalar_roundtrip():
    """longdouble has no Python counterpart, so tolist() returns the scalar
    itself rather than a float"""
    assert_scalar_roundtrip(np.longdouble("1.1"))
    assert_scalar_roundtrip(np.clongdouble(complex(1.1, 2.0)))


def test_np_ufuncs():
    obj = np.log1p
    encoded = jsonpickle.encode(obj)
    assert obj is jsonpickle.decode(encoded)


def test_np_ufunc_name_is_the_same_on_every_numpy():
    """numpy < 2.0 ufuncs have no __module__, but must still be encoded
    with the public name numpy 2.0 reports"""
    encoded = json.loads(jsonpickle.encode(np.log1p))
    assert encoded["importable_name"] == "numpy.log1p"


def test_ufunc_from_other_library_roundtrip():
    """ufuncs outside of numpy have no __module__ on any numpy version, and
    must be encoded with their public name, since the private module scipy
    defines them in is renamed between releases"""
    special = pytest.importorskip("scipy.special")
    encoded = jsonpickle.encode(special.expit)
    assert json.loads(encoded)["importable_name"] == "scipy.special.expit"
    assert jsonpickle.decode(encoded) is special.expit


def test_ufunc_name_ignores_modules_that_only_import_it(monkeypatch):
    special = pytest.importorskip("scipy.special")
    monkeypatch.setattr(jsonpickle.util, "_GLOBAL_MODULES", {})
    rival = types.ModuleType("a")
    rival.expit = special.expit
    monkeypatch.setitem(sys.modules, "a", rival)
    encoded = json.loads(jsonpickle.encode(special.expit))
    assert encoded["importable_name"] == "scipy.special.expit"


def test_unimportable_ufunc_is_replaced_with_none():
    ufunc = np.frompyfunc(lambda x: x, 1, 1)
    with pytest.warns(UserWarning, match="cannot pickle"):
        encoded = jsonpickle.encode(ufunc, warn=True)
    assert jsonpickle.decode(encoded) is None


class ThingWithDel:
    def __init__(self, data):
        self.data = data
        self.fn = None

    def __del__(self):
        if self.fn is not None:
            self.fn()


def test_no_external_references():
    """Ensure that no external references are held"""
    state = {"count": 0}  # How many times has the destructor been called?

    def destructor():
        state["count"] += 1

    obj = ThingWithDel(data=np.array([1, 2, 3]))

    obj_encoded = jsonpickle.encode(obj)
    obj.fn = destructor
    del obj

    obj2 = jsonpickle.decode(obj_encoded)
    obj2.fn = destructor
    del obj2

    assert state["count"] == 2
