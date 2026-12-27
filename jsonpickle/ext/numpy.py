from __future__ import annotations

import ast
import itertools
import json
import math
import sys
import warnings
import zlib
from types import ModuleType
from typing import Any, Literal, NoReturn, Protocol, cast

import numpy as np
import numpy.typing as npt

from ..handlers import BaseHandler, register, unregister
from ..util import (
    _find_global_module,
    b64decode,
    b64encode,
    importable_name,
    loadclass,
)

__all__ = ["register_handlers", "unregister_handlers"]


# matches `np.ndarray`, `np.generic`, and anything else with a `.dtype` attribute
class _HasDType(Protocol):
    @property
    def dtype(self) -> np.dtype[Any]: ...


native_byteorder: str = "<" if sys.byteorder == "little" else ">"


def get_byteorder(arr: _HasDType) -> str:
    """translate equals sign to native order"""
    byteorder = arr.dtype.byteorder
    return native_byteorder if byteorder == "=" else byteorder


def object_array(
    values: Any, shape: tuple[int, ...], order: Literal["C", "F"] = "C"
) -> npt.NDArray[Any]:
    """build an object array without numpy recursing into sequence elements"""
    flat = values if shape else [values]
    for _ in range(len(shape) - 1):
        flat = itertools.chain.from_iterable(flat)
    # np.fromiter accepts dtype=object since numpy 1.23
    arr = np.fromiter(flat, dtype=object, count=math.prod(shape))
    return np.asarray(arr.reshape(shape), order=order)


def array_tolist(arr: npt.NDArray[Any]) -> Any:
    """ndarray.tolist(), except that fixed-shape fields of a structured dtype
    also become lists instead of ndarray views into arr"""
    if not arr.dtype.names:
        return arr.tolist()
    fields = [array_tolist(arr[name]) for name in arr.dtype.names]
    return _zip_records(fields, arr.ndim)


def _zip_records(fields: list[Any], depth: int) -> Any:
    if depth == 0:
        return tuple(fields)
    return [_zip_records(list(row), depth - 1) for row in zip(*fields)]


class NumpyBaseHandler(BaseHandler):
    def flatten_dtype(self, dtype: npt.DTypeLike, data: dict[str, Any]) -> None:
        if hasattr(dtype, "tostring"):
            data["dtype"] = dtype.tostring()  # type: ignore[union-attr]
        else:
            dtype = str(dtype)
            prefix = "(numpy.record, "
            if dtype.startswith(prefix):
                dtype = dtype[len(prefix) : -1]
            data["dtype"] = dtype

    def restore_dtype(self, data: dict[str, Any]) -> np.dtype[Any]:
        dtype = data["dtype"]
        if dtype.startswith(("{", "[")):
            dtype = ast.literal_eval(dtype)
        return np.dtype(dtype)  # type: ignore[no-any-return]


class NumpyDTypeHandler(NumpyBaseHandler):
    def flatten(self, obj: npt.DTypeLike, data: dict[str, Any]) -> dict[str, Any]:
        self.flatten_dtype(obj, data)
        return data

    def restore(self, data: dict[str, Any]) -> npt.DTypeLike:
        return self.restore_dtype(data)


class NumpyGenericHandler(NumpyBaseHandler):
    def flatten(self, obj: npt.NDArray[Any], data: dict[str, Any]) -> dict[str, Any]:
        self.flatten_dtype(obj.dtype.newbyteorder("N"), data)
        value = obj.tolist()
        if isinstance(value, np.generic):
            # extended-precision scalars have no Python counterpart, so
            # tolist() hands back the scalar itself; store its text form
            value = str(obj)
        data["value"] = self.context.flatten(value, reset=False)
        return data

    def restore(self, data: dict[str, Any]) -> Any:
        value = self.context.restore(data["value"], reset=False)
        # rebuild through the dtype, not dtype.type(value): the scalar
        # constructor ignores everything the dtype carries beyond its kind,
        # such as the datetime64/timedelta64 unit and the field layout of a
        # structured scalar
        return np.array(value, dtype=self.restore_dtype(data))[()]


class NumpyDatetimeHandler(NumpyGenericHandler):
    """Retained for backwards compatibility; datetime64 needs no special case"""


class UnpickleableNumpyGenericHandler(NumpyGenericHandler):
    """
    From issue #381, this is used for simplifying the output of numpy arrays
    when unpicklable=False (the default is True).
    """

    # TODO: narrow return value down from Any
    def flatten(self, obj: npt.NDArray[Any], data: dict[str, Any]) -> Any:
        if not self.context.unpicklable:
            return self.context.flatten(obj.tolist(), reset=False)
        else:
            return super(NumpyGenericHandler, self).flatten(obj, data)

    def restore(self, data: dict[str, Any]) -> NoReturn:
        raise NotImplementedError


class NumpyNDArrayHandler(NumpyBaseHandler):
    """Stores arrays as text representation, without regard for views"""

    def flatten_flags(self, obj: npt.NDArray[Any], data: dict[str, Any]) -> None:
        if obj.flags.writeable is False:
            data["writeable"] = False

    def restore_flags(self, data: dict[str, Any], arr: npt.NDArray[Any]) -> None:
        if not data.get("writeable", True):
            arr.flags.writeable = False

    def flatten(self, obj: npt.NDArray[Any], data: dict[str, Any]) -> dict[str, Any]:
        self.flatten_dtype(obj.dtype.newbyteorder("N"), data)
        self.flatten_flags(obj, data)
        data["values"] = self.context.flatten(array_tolist(obj), reset=False)
        if 0 in obj.shape or obj.dtype == object:
            # add shape information explicitly as it cannot be
            # inferred from an empty list or a list of sequence objects
            data["shape"] = obj.shape
        return data

    def restore(self, data: dict[str, Any]) -> npt.NDArray[Any]:
        values = self.context.restore(data["values"], reset=False)
        dtype = self.restore_dtype(data)
        shape = data.get("shape", None)
        if dtype == object and shape is not None:
            arr = object_array(values, tuple(shape), data.get("order", "C"))
        else:
            arr = np.array(values, dtype=dtype, order=data.get("order", "C"))
            if shape is not None:
                arr = arr.reshape(shape)

        self.restore_flags(data, arr)
        return arr


class NumpyNDArrayHandlerBinary(NumpyNDArrayHandler):
    """stores arrays with size greater than 'size_threshold' as
    (optionally) compressed base64

    Notes
    -----
    This would be easier to implement using np.save/np.load, but
    that would be less language-agnostic
    """

    def __init__(
        self, size_threshold: int = 16, compression: ModuleType = zlib
    ) -> None:
        """
        :param size_threshold: nonnegative int or None
            valid values for 'size_threshold' are all nonnegative
            integers and None
            if size_threshold is None, values are always stored as nested lists
        :param compression: a compression module or None
            valid values for 'compression' are {zlib, bz2, None}
            if compression is None, no compression is applied
        """
        self.size_threshold = size_threshold
        self.compression = compression

    def flatten_byteorder(self, obj: npt.NDArray[Any], data: dict[str, Any]) -> None:
        byteorder = obj.dtype.byteorder
        if byteorder != "|":
            data["byteorder"] = get_byteorder(obj)

    def restore_byteorder(self, data: dict[str, Any], arr: npt.NDArray[Any]) -> None:
        byteorder = data.get("byteorder", None)
        if byteorder:
            arr.dtype = arr.dtype.newbyteorder(byteorder)  # type: ignore[misc]

    def flatten(self, obj: npt.NDArray[Any], data: dict[str, Any]) -> dict[str, Any]:
        """encode numpy to json"""
        small = self.size_threshold is None or self.size_threshold >= obj.size
        if small or (obj.dtype.hasobject and obj.dtype != object):
            # encode as text
            data = super().flatten(obj, data)
        else:
            # encode as binary
            if obj.dtype == object:
                # There's a bug deep in the bowels of numpy that causes a
                # segfault when round-tripping an ndarray of dtype object.
                # E.g., the following will result in a segfault:
                #     import numpy as np
                #     arr = np.array([str(i) for i in range(3)],
                #                    dtype=object)
                #     dtype = arr.dtype
                #     shape = arr.shape
                #     buf = arr.tobytes()
                #     del arr
                #     arr = np.ndarray(buffer=buf, dtype=dtype,
                #                      shape=shape).copy()
                # So, save as a binary-encoded list in this case
                buf = json.dumps(obj.tolist()).encode()
            elif hasattr(obj, "tobytes"):
                # numpy docstring is lacking as of 1.11.2,
                # but this is the option we need
                buf = obj.tobytes(order="A")
            else:
                # numpy < 1.9 compatibility
                buf = obj.tostring(order="a")  # type: ignore[attr-defined]
            if self.compression:
                buf = self.compression.compress(buf)
            data["values"] = b64encode(buf)
            data["shape"] = obj.shape
            self.flatten_dtype(obj.dtype.newbyteorder("N"), data)
            self.flatten_byteorder(obj, data)
            self.flatten_flags(obj, data)

            # tobytes(order="A") only emits Fortran order for
            # f-contiguous arrays; any other layout is written in C order
            if obj.flags.f_contiguous and not obj.flags.c_contiguous:
                data["order"] = "F"

        return data

    def restore(self, data: dict[str, Any]) -> npt.NDArray[Any]:
        """decode numpy from json"""
        values = data["values"]
        if isinstance(values, list):
            # decode text representation
            arr = super().restore(data)
        elif isinstance(values, (int, float)):
            # single-value array
            arr = np.array([values], dtype=self.restore_dtype(data))
        else:
            # decode binary representation
            dtype = self.restore_dtype(data)
            buf = b64decode(values)
            if self.compression:
                buf = self.compression.decompress(buf)
            # See note above about segfault bug for numpy dtype object. Those
            # are saved as a list to work around that.
            if dtype == object:
                values = json.loads(buf.decode())
                arr = object_array(values, tuple(data["shape"]), data.get("order", "C"))
            elif dtype.hasobject:
                raise ValueError(f"Cannot read numpy dtype {dtype} from binary data!")
            else:
                arr = np.ndarray(
                    buffer=buf,
                    dtype=dtype,
                    shape=data.get("shape"),  # type: ignore[arg-type]
                    order=data.get("order", "C"),
                ).copy(order="A")  # copy to own the data, keeping its memory order
                self.restore_byteorder(data, arr)
            self.restore_flags(data, arr)

        return arr


class NumpyNDArrayHandlerView(NumpyNDArrayHandlerBinary):
    """Pickles references inside ndarrays, or array-views

    Notes
    -----
    The current implementation has some restrictions.

    'base' arrays, or arrays which are viewed by other arrays,
    must be f-or-c-contiguous.
    This is not such a large restriction in practice, because all
    numpy array creation is c-contiguous by default.
    Relaxing this restriction would be nice though; especially if
    it can be done without bloating the design too much.

    Furthermore, ndarrays which are views of array-like objects
    implementing __array_interface__,
    but which are not themselves nd-arrays, are deepcopied with
    a warning (by default),
    as we cannot guarantee whatever custom logic such classes
    implement is correctly reproduced.
    """

    def __init__(
        self,
        mode: str = "warn",
        size_threshold: int = 16,
        compression: ModuleType = zlib,
    ) -> None:
        """
        :param mode: {'warn', 'raise', 'ignore'}
            How to react when encountering array-like objects whose
            references we cannot safely serialize
        :param size_threshold: nonnegative int or None
            valid values for 'size_threshold' are all nonnegative
            integers and None
            if size_threshold is None, values are always stored as nested lists
        :param compression: a compression module or None
            valid values for 'compression' are {zlib, bz2, None}
            if compression is None, no compression is applied
        """
        super().__init__(size_threshold, compression)
        self.mode = mode

    def _flatten_values_for_readability(
        self, obj: npt.NDArray[Any], data: dict[str, Any]
    ) -> None:
        """Add a human-readable values entry without touching the
        reference bookkeeping.

        When an array is stored by reference to a base, the values entry is
        purely decorative: restore reconstructs the array from base and
        never reads it back. Flattening the values through self.context
        would register additional py/id references that the restore step
        does not mirror, desynchronizing the id counters and making later
        py/id references resolve to the wrong object (see #449). Snapshot
        and restore the reference state so the decorative flatten is a no-op as
        far as py/id allocation is concerned.
        """
        context = self.context
        saved_objs = dict(context._objs)
        saved_flattened = dict(context._flattened)
        super(NumpyNDArrayHandlerBinary, self).flatten(obj, data)
        context._objs = saved_objs
        context._flattened = saved_flattened

    def flatten(self, obj: npt.NDArray[Any], data: dict[str, Any]) -> dict[str, Any]:
        """encode numpy to json"""
        base = obj.base
        deepcopy_failed = False
        if obj.dtype.hasobject or (base is None and obj.flags.forc):
            # store by value
            data = super().flatten(obj, data)
            # ensure that views on arrays stored as text
            # are interpreted correctly
            if not obj.flags.c_contiguous:
                data["order"] = "F"
        elif isinstance(base, np.ndarray) and base.flags.forc:
            # store by reference
            data["base"] = self.context.flatten(base, reset=False)

            offset = obj.ctypes.data - base.ctypes.data
            if offset:
                data["offset"] = offset

            if not obj.flags.c_contiguous:
                data["strides"] = obj.strides

            data["shape"] = obj.shape
            self.flatten_dtype(obj.dtype.newbyteorder("N"), data)
            self.flatten_flags(obj, data)

            if get_byteorder(obj) != "|":
                # the byteorder is stored relative to the base, which restore
                # mirrors by starting from the restored base's dtype; a base
                # without a byteorder (e.g. uint8) comes back as native
                base_byteorder = get_byteorder(base)
                if base_byteorder == "|":
                    base_byteorder = native_byteorder
                if get_byteorder(obj) != base_byteorder:
                    data["byteorder"] = "S"

            if self.size_threshold is None or self.size_threshold >= obj.size:
                # not used in restore since base is present, but
                # include values for human-readability
                self._flatten_values_for_readability(obj, data)
        elif base is not None:
            try:
                base_buf = np.frombuffer(base, dtype=np.uint8)
            except (TypeError, ValueError):
                base_buf = None

            allow_buffer_base = False
            if base_buf is not None and base_buf.flags.forc:
                if isinstance(base, (bytes, bytearray)):
                    allow_buffer_base = obj.dtype.fields is not None
                else:
                    allow_buffer_base = True

            if allow_buffer_base:
                assert base_buf is not None
                if isinstance(base, (bytes, bytearray)):
                    base_store = base
                elif isinstance(base, memoryview):
                    base_store = base.tobytes()
                else:
                    base_store = base_buf.tobytes()

                data["base"] = self.context.flatten(base_store, reset=False)

                offset = obj.ctypes.data - base_buf.ctypes.data
                if offset:
                    data["offset"] = offset

                if not obj.flags.c_contiguous:
                    data["strides"] = obj.strides

                data["shape"] = obj.shape
                self.flatten_dtype(obj.dtype.newbyteorder("N"), data)
                self.flatten_flags(obj, data)

                if get_byteorder(obj) != "|":
                    data["byteorder"] = get_byteorder(obj)

                if self.size_threshold is None or self.size_threshold >= obj.size:
                    # not used in restore since base is present, but
                    # include values for human-readability
                    self._flatten_values_for_readability(obj, data)
            else:
                deepcopy_failed = True
        else:
            deepcopy_failed = True

        if deepcopy_failed:
            # store a deepcopy or fail
            if self.mode == "warn":
                msg = (
                    "ndarray is defined by reference to an object "
                    "we do not know how to serialize. "
                    "A deep copy is serialized instead, breaking "
                    "memory aliasing."
                )
                warnings.warn(msg)
            elif self.mode == "raise":
                msg = (
                    "ndarray is defined by reference to an object we do "
                    "not know how to serialize."
                )
                raise ValueError(msg)
            data = super().flatten(obj.copy(), data)

        return data

    def restore(self, data: dict[str, Any]) -> npt.NDArray[Any]:
        """decode numpy from json"""
        base = data.get("base", None)
        if base is None:
            # decode array with owndata=True
            arr = super().restore(data)
        else:
            # decode array view, which references the data of another array
            base = self.context.restore(base, reset=False)
            buffer: Any
            if isinstance(base, np.ndarray):
                buffer = base.data
            elif isinstance(base, (bytes, bytearray, memoryview)):
                buffer = base
            else:
                # the object is probably a nested list
                base = np.array(base)
                buffer = base.data
            if isinstance(base, np.ndarray):
                assert base.flags.forc, (
                    "Current implementation assumes base is C or F contiguous"
                )

            dtype = self.restore_dtype(data)
            offset = data.get("offset", 0)
            if isinstance(base, np.ndarray) and dtype.hasobject and dtype == base.dtype:
                # this is an object array view from jsonpickle < 5.0.0, so we copy its
                # elements out of the base by index
                shape = tuple(data["shape"])
                strides = data.get("strides") or np.empty(shape, dtype).strides
                indices = np.indices(shape)
                pos = np.asarray(offset + sum(i * s for i, s in zip(indices, strides)))
                if (pos % dtype.itemsize).any() or pos.min(initial=0) < 0:
                    raise ValueError(
                        f"Cannot view numpy dtype {dtype} at offset {offset}!"
                    )
                arr = cast(
                    npt.NDArray[Any], base.ravel(order="K")[pos // dtype.itemsize]
                )
                self.restore_flags(data, arr)
                return arr
            if dtype.hasobject or offset < 0:
                raise ValueError(f"Cannot view numpy dtype {dtype} at offset {offset}!")
            if isinstance(base, np.ndarray):
                # a view's byteorder is relative to its base, so start from
                # the byteorder the base was actually restored with
                dtype = dtype.newbyteorder(base.dtype.byteorder)
            arr = np.ndarray(
                buffer=buffer,
                dtype=dtype.newbyteorder(data.get("byteorder", "|")),
                shape=data.get("shape"),  # type: ignore[arg-type]
                offset=offset,
                strides=data.get("strides", None),
            )

            self.restore_flags(data, arr)

        return arr


class NumpyUfuncHandler(BaseHandler):
    def flatten(self, obj: np.ufunc, data: dict[str, Any]) -> dict[str, Any] | None:
        if hasattr(obj, "__module__"):
            data["importable_name"] = importable_name(obj)
            return data
        # ufuncs have no __module__ before numpy 2.0, and ones from other libraries
        # (e.g. scipy.special) don't have one on any numpy version
        module = _find_global_module(obj, obj.__name__)
        if module is None:
            # e.g. np.frompyfunc results, which aren't importable from anywhere
            return None
        data["importable_name"] = f"{module}.{obj.__name__}"
        return data

    def restore(self, obj: dict[str, Any]) -> np.ufunc:
        # it seems proper practice to make mypy happy that it can't return None here
        # is to use the cast
        return cast(np.ufunc, loadclass(obj["importable_name"]))


def register_handlers(
    ndarray_mode: str = "warn",
    ndarray_size_threshold: int = 16,
    ndarray_compression: ModuleType = zlib,
) -> None:
    """Register handlers for numpy types

    :param ndarray_abc_xyz: Forward constructor arguments to NumpyNDArrayHandlerView.
        Options with an 'ndarray_' prefix correspond to the same-named
        NumpyNDArrayHandlerView constructor options, sans the 'ndarray_' prefix.
    """
    ndarray_handler = NumpyNDArrayHandlerView(
        mode=ndarray_mode,
        size_threshold=ndarray_size_threshold,
        compression=ndarray_compression,
    )
    register(np.ndarray, ndarray_handler, base=True)  # type: ignore[arg-type]
    register(np.dtype, NumpyDTypeHandler, base=True)
    register(np.generic, NumpyGenericHandler, base=True)
    # Numpy 1.20 has custom dtypes that must be registered separately.
    register(np.dtype(np.void).__class__, NumpyDTypeHandler, base=True)
    register(np.dtype(np.float32).__class__, NumpyDTypeHandler, base=True)
    register(np.dtype(np.int32).__class__, NumpyDTypeHandler, base=True)
    register(np.dtype(np.datetime64).__class__, NumpyDTypeHandler, base=True)
    register(np.datetime64, NumpyDatetimeHandler, base=True)
    # other handlers
    register(np.ufunc, NumpyUfuncHandler, base=True)


def unregister_handlers() -> None:
    """Remove numpy handlers from the handler registry"""
    unregister(np.dtype)
    unregister(np.generic)
    unregister(np.ndarray)
    # Numpy 1.20 dtypes
    unregister(np.dtype(np.void).__class__)
    unregister(np.dtype(np.float32).__class__)
    unregister(np.dtype(np.int32).__class__)
    unregister(np.dtype(np.datetime64).__class__)
    # other handlers
    unregister(np.ufunc)
