# Copyright (C) 2008 John Paulett (john -at- paulett.org)
# Copyright (C) 2009-2018 David Aguilar (davvid -at- gmail.com)
# All rights reserved.
#
# This software is licensed as described in the file COPYING, which
# you should have received as part of this distribution.

"""Helper functions for pickling and unpickling.  Most functions assist in
determining the type of an object.
"""

import base64
import binascii
import collections
import inspect
import io
import operator
import sys
import time
import types
import warnings
from collections.abc import Callable, Iterable, Iterator
from typing import Any, TypeVar

from . import tags

# key
K = TypeVar("K")
# value
V = TypeVar("V")
# type
T = TypeVar("T")

_ITERATOR_TYPE: type = type(iter(""))
# Protocol used when asking objects to reduce themselves. 4 is the lowest
# protocol that encodes datetime's PEP 495 fold bit; 2 silently drops it.
PICKLE_PROTOCOL: int = 4
SEQUENCES: tuple[type] = (list, set, tuple)  # type: ignore[assignment]
SEQUENCES_SET: set[type] = {list, set, tuple}
PRIMITIVES: set[type] = {str, bool, int, float, type(None)}
FUNCTION_TYPES: set[type] = {
    types.FunctionType,
    types.MethodType,
    types.LambdaType,
    types.BuiltinFunctionType,
    types.BuiltinMethodType,
}
# Internal set for NON_REDUCIBLE_TYPES that excludes MethodType to allow method round-trip
_NON_REDUCIBLE_FUNCTION_TYPES: set[type] = FUNCTION_TYPES - {types.MethodType}
NON_REDUCIBLE_TYPES: set[type] = (
    {
        list,
        dict,
        set,
        tuple,
        object,
        bytes,
    }
    | PRIMITIVES
    | _NON_REDUCIBLE_FUNCTION_TYPES
)
NON_CLASS_TYPES: set[type] = {
    list,
    dict,
    set,
    tuple,
    bytes,
} | PRIMITIVES
_TYPES_IMPORTABLE_NAMES: dict[type | Callable[..., Any], str] = {
    getattr(types, name): f"types.{name}"
    for name in types.__all__
    if name.endswith("Type")
}
# for module lookup
_MISSING = object()
_MAIN_MODULES = ("__main__", "__mp_main__")
_GLOBAL_MODULES: dict[tuple[int, str], str] = {}


def _is_type(obj: Any) -> bool:
    """Returns True is obj is a reference to a type.

    >>> _is_type(1)
    False

    >>> _is_type(object)
    True

    >>> class Klass: pass
    >>> _is_type(Klass)
    True
    """
    # use "isinstance" and not "is" to allow for metaclasses
    return isinstance(obj, type)


def has_method(obj: Any, name: str) -> bool:
    # false if attribute doesn't exist
    if not hasattr(obj, name):
        return False
    func = getattr(obj, name)

    # builtin descriptors like __getnewargs__
    if isinstance(func, types.BuiltinMethodType):
        return True

    # note that FunctionType has a different meaning in py2/py3
    if not isinstance(func, (types.MethodType, types.FunctionType)):
        return False

    # need to go through __dict__'s since in py3
    # methods are essentially descriptors

    # __class__ for old-style classes
    base_type = obj if _is_type(obj) else obj.__class__
    original = None
    # there is no .mro() for old-style classes
    for subtype in inspect.getmro(base_type):
        original = vars(subtype).get(name)
        if original is not None:
            break

    # name not found in the mro
    if original is None:
        return False

    # static methods are always fine
    if isinstance(original, staticmethod):
        return True

    # at this point, the method has to be an instancemthod or a classmethod
    if not isinstance(func, types.MethodType):
        return False
    bound_to = func.__self__

    # class methods
    if isinstance(original, classmethod):
        return isinstance(bound_to, type) and issubclass(base_type, bound_to)

    # bound methods
    return isinstance(obj, type(bound_to))


def _is_object(obj: Any) -> bool:
    """Returns True is obj is a reference to an object instance.

    >>> _is_object(1)
    True

    >>> _is_object(object())
    True

    >>> _is_object(lambda x: 1)
    False
    """
    return isinstance(obj, object) and not isinstance(
        obj, (type, types.FunctionType, types.BuiltinFunctionType)
    )


def _is_not_class(obj: Any) -> bool:
    """Determines if the object is not a class or a class instance.
    Used for serializing properties.
    """
    return type(obj) in NON_CLASS_TYPES


def _is_primitive(obj: Any) -> bool:
    """Helper method to see if the object is a basic data type. Unicode strings,
    integers, longs, floats, booleans, and None are considered primitive
    and will return True when passed into *_is_primitive()*

    >>> _is_primitive(3)
    True
    >>> _is_primitive([4,4])
    False
    """
    return type(obj) in PRIMITIVES


def _is_enum(obj: Any) -> bool:
    """Is the object an enum?"""
    return "enum" in sys.modules and isinstance(obj, sys.modules["enum"].Enum)


def _is_dictionary_subclass(obj: Any) -> bool:
    """Returns True if *obj* is a subclass of the dict type. *obj* must be
    a subclass and not the actual builtin dict.

    >>> class Temp(dict): pass
    >>> _is_dictionary_subclass(Temp())
    True
    """
    # TODO: add UserDict
    return (
        hasattr(obj, "__class__")
        and issubclass(obj.__class__, dict)
        and type(obj) is not dict
    )


def _is_sequence_subclass(obj: Any) -> bool:
    """Returns True if *obj* is a subclass of list, set or tuple.

    *obj* must be a subclass and not the actual builtin, such
    as list, set, tuple, etc..

    >>> class Temp(list): pass
    >>> _is_sequence_subclass(Temp())
    True
    """
    return (
        hasattr(obj, "__class__")
        and issubclass(obj.__class__, SEQUENCES)
        and type(obj) not in SEQUENCES_SET
    )


def _is_noncomplex(obj: Any) -> bool:
    """Returns True if *obj* is a special (weird) class, that is more complex
    than primitive data types, but is not a full object. Including:

        * :class:`~time.struct_time`
    """
    return type(obj) is time.struct_time


def _is_function(obj: Any) -> bool:
    """Returns true if passed a function

    >>> _is_function(lambda x: 1)
    True

    >>> _is_function(locals)
    True

    >>> def method(): pass
    >>> _is_function(method)
    True

    >>> _is_function(1)
    False
    """
    return type(obj) in FUNCTION_TYPES


def _is_module_function(obj: Any) -> bool:
    """Return True if `obj` is a module-global function

    >>> import os
    >>> _is_module_function(os.path.exists)
    True

    >>> _is_module_function(lambda: None)
    False

    """

    return (
        hasattr(obj, "__class__")
        and isinstance(obj, (types.FunctionType, types.BuiltinFunctionType))
        and hasattr(obj, "__module__")
        and hasattr(obj, "__name__")
        and obj.__name__ != "<lambda>"
    ) or _is_cython_function(obj)


def _is_picklable(name: str, value: types.FunctionType) -> bool:
    """Return True if an object can be pickled

    >>> import os
    >>> _is_picklable('os', os)
    True

    >>> def foo(): pass
    >>> _is_picklable('foo', foo)
    True

    >>> _is_picklable('foo', lambda: None)
    False

    """
    if name in tags.RESERVED:
        return False
    return _is_module_function(value) or not _is_function(value)


def _is_installed(module: str) -> bool:
    """Tests to see if ``module`` is available on the sys.path

    >>> _is_installed('sys')
    True
    >>> _is_installed('hopefullythisisnotarealmodule')
    False

    """
    try:
        __import__(module)
        return True
    except ImportError:
        return False


def _is_list_like(obj: Any) -> bool:
    return hasattr(obj, "__getitem__") and hasattr(obj, "append")


def _is_iterator(obj: Any) -> bool:
    return isinstance(obj, Iterator) and not isinstance(obj, io.IOBase)


def _is_collections(obj: Any) -> bool:
    try:
        return type(obj).__module__ == "collections"
    except Exception:  # ruff: ignore[BLE001]
        return False


def _is_reducible_sequence_subclass(obj: Any) -> bool:
    return hasattr(obj, "__class__") and issubclass(obj.__class__, SEQUENCES)


def _is_reducible(obj: Any) -> bool:
    """
    Returns false if of a type which have special casing,
    and should not have their __reduce__ methods used
    """
    # defaultdicts may contain functions which we cannot serialise
    if _is_collections(obj) and not isinstance(obj, collections.defaultdict):
        return True
    return not (
        type(obj) in NON_REDUCIBLE_TYPES
        or obj is object
        or _is_dictionary_subclass(obj)
        or isinstance(obj, types.ModuleType)
        or _is_reducible_sequence_subclass(obj)
        or _is_list_like(obj)
        or isinstance(getattr(obj, "__slots__", None), _ITERATOR_TYPE)
        or (_is_type(obj) and obj.__module__ == "datetime")
    )


def _is_cython_function(obj: Any) -> bool:
    """Returns true if the object is a reference to a Cython function"""
    return (
        callable(obj)
        and hasattr(obj, "__repr__")
        and repr(obj).startswith("<cyfunction ")
    )


def _is_readonly(obj: Any, attr: str, value: Any) -> bool:
    # CPython 3.11+ has 0-cost try/except, please use up-to-date versions!
    try:
        setattr(obj, attr, value)
        return False
    except AttributeError:
        # this is okay, it means the attribute couldn't be set
        return True
    except TypeError:
        # this should only be happening when obj is a dict
        # as these errors happen when attr isn't a str
        return True


def in_dict(obj: Any, key: str, default: bool = False) -> bool:
    """
    Returns true if key exists in obj.__dict__; false if not in.
    If obj.__dict__ is absent, return default
    """
    return (key in obj.__dict__) if getattr(obj, "__dict__", None) else default


def in_slots(obj: Any, key: str, default: bool = False) -> bool:
    """
    Returns true if key exists in obj.__slots__; false if not in.
    If obj.__slots__ is absent, return default
    """
    return (key in obj.__slots__) if getattr(obj, "__slots__", None) else default


def has_reduce(obj: Any) -> tuple[bool, bool]:
    """
    Tests if __reduce__ or __reduce_ex__ exists in the object dict or
    in the class dicts of every class in the MRO *except object*.

    Returns a tuple of booleans (has_reduce, has_reduce_ex)
    """

    if not _is_reducible(obj) or _is_type(obj):
        return (False, False)

    # in this case, reduce works and is desired
    # notwithstanding depending on default object
    # reduce
    if _is_noncomplex(obj):
        return (False, True)

    has_reduce = False
    has_reduce_ex = False

    REDUCE = "__reduce__"
    REDUCE_EX = "__reduce_ex__"

    # For object instance
    has_reduce = in_dict(obj, REDUCE) or in_slots(obj, REDUCE)
    has_reduce_ex = in_dict(obj, REDUCE_EX) or in_slots(obj, REDUCE_EX)

    # turn to the MRO
    for base in type(obj).__mro__:
        if _is_reducible(base):
            has_reduce = has_reduce or in_dict(base, REDUCE)
            has_reduce_ex = has_reduce_ex or in_dict(base, REDUCE_EX)
        if has_reduce and has_reduce_ex:
            return (has_reduce, has_reduce_ex)

    # for things that don't have a proper dict but can be
    # getattred (rare, but includes some builtins)
    cls = type(obj)
    object_reduce = getattr(object, REDUCE)
    object_reduce_ex = getattr(object, REDUCE_EX)
    if not has_reduce:
        has_reduce_cls = getattr(cls, REDUCE, False)
        if has_reduce_cls is not object_reduce:
            has_reduce = has_reduce_cls

    if not has_reduce_ex:
        has_reduce_ex_cls = getattr(cls, REDUCE_EX, False)
        if has_reduce_ex_cls is not object_reduce_ex:
            has_reduce_ex = has_reduce_ex_cls

    return (has_reduce, has_reduce_ex)


def translate_module_name(module: str) -> str:
    """Rename builtin modules to a consistent module name.

    Prefer the more modern naming.

    This is used so that references to Python's `builtins` module can
    be loaded in both Python 2 and 3.  We remap to the "__builtin__"
    name and unmap it when importing.

    Map the Python2 `exceptions` module to `builtins` because
    `builtins` is a superset and contains everything that is
    available in `exceptions`, which makes the translation simpler.

    See untranslate_module_name() for the reverse operation.
    """
    lookup = {"__builtin__": "builtins", "exceptions": "builtins"}
    return lookup.get(module, module)


def _0_9_6_compat_untranslate(module: str) -> str:
    """Provide compatibility for pickles created with jsonpickle 0.9.6 and
    earlier, remapping `exceptions` and `__builtin__` to `builtins`.
    """
    lookup = {"__builtin__": "builtins", "exceptions": "builtins"}
    return lookup.get(module, module)


def untranslate_module_name(module: str) -> str:
    """Rename module names mention in JSON to names that we can import

    This reverses the translation applied by translate_module_name() to
    a module name available to the current version of Python.

    """
    return _0_9_6_compat_untranslate(module)


def importable_name(cls: type | Callable[..., Any]) -> str:
    """
    >>> class Example(object):
    ...     pass

    >>> ex = Example()
    >>> importable_name(ex.__class__) == 'jsonpickle.util.Example'
    True
    >>> importable_name(type(25)) == 'builtins.int'
    True
    >>> importable_name(object().__str__.__class__) == 'types.MethodWrapperType'
    True
    >>> importable_name(False.__class__) == 'builtins.bool'
    True
    >>> importable_name(AttributeError) == 'builtins.AttributeError'
    True
    >>> import argparse
    >>> importable_name(type(argparse.ArgumentParser().add_argument)) == 'types.MethodType'
    True

    """
    types_importable_name = _TYPES_IMPORTABLE_NAMES.get(cls)
    if types_importable_name is not None:
        return types_importable_name

    # Use the fully-qualified name if available (Python >= 3.3)
    name = getattr(cls, "__qualname__", cls.__name__)
    module = translate_module_name(cls.__module__)
    if not module and hasattr(cls, "__self__"):
        if hasattr(cls.__self__, "__module__"):
            module = cls.__self__.__module__
        else:
            module = cls.__self__.__class__.__module__
    result = f"{module}.{name}"

    # A decorator that replaces a function at module level with a wrapper
    # object leaves the original function reachable only through that wrapper.
    # The function's qualname still names the (now rebound) module attribute,
    # so the plain path resolves to the wrapper on load and decodes to the
    # wrong type. When the binding is not the function itself, look for an
    # attribute on it that holds this exact function and encode that longer
    # path, which loadclass() already supports (it walks dotted attributes).
    if isinstance(cls, types.FunctionType) and "." not in name:
        mod = sys.modules.get(cls.__module__)
        if mod is not None:
            binding = getattr(mod, name, None)
            if binding is not cls:
                for attr in ("__wrapped__", "func", "__func__"):
                    if getattr(binding, attr, None) is cls:
                        return f"{result}.{attr}"
    return result


def _getattr_path(obj: Any, path: str) -> Any:
    """Follow a dotted attribute path, returning _MISSING if any part is missing"""
    for name in path.split("."):
        try:
            obj = getattr(obj, name)
        except Exception:  # ruff: ignore[BLE001]
            # a module's __getattr__ can raise anything
            return _MISSING
    return obj


def _find_global_module(obj: Any, name: str) -> str | None:
    """Find the module that obj can be imported from as name

    This is similar to pickle.whichmodule except that it prefers the public package that
    re-exports obj over the module obj is defined in. That module is often
    private and gets renamed between releases (scipy.special.expit is in
    scipy.special._ufuncs before scipy 1.15 and scipy.special._special_ufuncs
    after), which would make the output unreadable by other versions.
    """
    key = (id(obj), name)
    module = _GLOBAL_MODULES.get(key)
    # ids are reused once an object is freed, so check the cached module still has obj
    if module is not None:
        module_obj = sys.modules.get(module)
        if module_obj is not None and _getattr_path(module_obj, name) is obj:
            return module
    holders = [
        module_name
        for module_name, module_obj in list(sys.modules.items())
        if module_obj is not None and _getattr_path(module_obj, name) is obj
    ]
    if not holders:
        return None

    def rank(module_name: str) -> tuple[bool, bool, bool, int, str]:
        return (
            # the running script, which other processes can't import, goes last
            module_name in _MAIN_MODULES,
            # then public modules before private ones
            any(part.startswith("_") for part in module_name.split(".")),
            # then the library's own packages before modules that only import obj
            not any(holder.startswith(f"{module_name}.") for holder in holders),
            module_name.count("."),
            module_name,
        )

    module = min(holders, key=rank)
    if len(_GLOBAL_MODULES) >= 256:
        _GLOBAL_MODULES.clear()
    _GLOBAL_MODULES[key] = module
    return module


def b64encode(data: bytes) -> str:
    """
    Encode binary data to ascii text in base64. Data must be bytes.
    """
    return base64.b64encode(data).decode("ascii")


def b64decode(payload: str) -> bytes:
    """
    Decode payload - must be ascii text.
    """
    try:
        return base64.b64decode(payload, validate=True)
    except (TypeError, binascii.Error) as error:
        # we can't tell the difference between an empty result and an empty payload
        # so we warn rather than discarding the data silently
        warnings.warn(f"jsonpickle could not decode base64 payload: {error}")
        return b""


def b85encode(data: bytes) -> str:
    """
    Encode binary data to ascii text in base85. Data must be bytes.
    """
    return base64.b85encode(data).decode("ascii")


def b85decode(payload: bytes) -> bytes:
    """
    Decode payload - must be ascii text.
    """
    try:
        return base64.b85decode(payload)
    except (TypeError, ValueError) as error:
        # we can't tell the difference between an empty result and an empty payload
        # so we warn rather than discarding the data silently
        warnings.warn(f"jsonpickle could not decode base85 payload: {error}")
        return b""


def itemgetter(
    obj: Any,
    getter: Callable[[Any], Any] = operator.itemgetter(0),
) -> str:
    return str(getter(obj))


def items(
    obj: dict[Any, Any],
    exclude: Iterable[Any] = (),
) -> Iterator[tuple[Any, Any]]:
    """
    This can't be easily replaced by dict.items() because this has the exclude parameter.
    Keep it for now.
    """
    for k, v in obj.items():
        if k in exclude:
            continue
        yield k, v


def loadclass(
    module_and_name: str, classes: dict[str, type] | None = None
) -> Any | None:
    """Loads the module and returns the class.

    >>> cls = loadclass('datetime.datetime')
    >>> cls.__name__
    'datetime'

    >>> loadclass('does.not.exist')

    >>> loadclass('builtins.int')()
    0

    """
    # Check if the class exists in a caller-provided scope
    if classes:
        try:
            return classes[module_and_name]
        except KeyError:
            # maybe they didn't provide a fully qualified path
            try:
                return classes[module_and_name.rsplit(".", 1)[-1]]
            except KeyError:
                pass
    # Otherwise, load classes from globally-accessible imports
    names = module_and_name.split(".")
    # First assume that everything up to the last dot is the module name,
    # then try other splits to handle classes that are defined within
    # classes
    for up_to in range(len(names) - 1, 0, -1):
        module = untranslate_module_name(".".join(names[:up_to]))
        try:
            __import__(module)
            obj = sys.modules[module]
            for class_name in names[up_to:]:
                obj = getattr(obj, class_name)
            return obj
        except (AttributeError, ImportError, ValueError):
            continue
    # NoneType is a special case and can not be imported/created
    if module_and_name == "builtins.NoneType":
        return type(None)
    return None
