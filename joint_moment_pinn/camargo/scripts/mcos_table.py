#!/usr/bin/env python3
"""Read MATLAB ``table`` objects from v7 (non-HDF5) MAT files without MATLAB.

MATLAB saves classdef objects (``table``, ``categorical``, ``string`` ...) as
MCOS opaque objects.  In a v7 MAT file the variable itself holds only a small
uint32 reference ``[0xDD000000, ndims, dims..., object_ids..., class_id]``.
All property values live in the file's subsystem, which is the last, unnamed
variable (``scipy.io.loadmat`` returns it as the ``__function_workspace__``
uint8 blob).  The subsystem is itself a MAT stream holding a struct whose
``MCOS`` field is a ``FileWrapper__`` opaque object.  That object wraps a
cell array laid out as follows:

* cell 0: uint8 metadata.  It holds an int32 version (2-4), the number of
  names, 8 region offsets, a NUL-separated names table and these regions:
  class list (namespace, name), saveobj property lists, object list (class id,
  saveobj id, property-list id, dynamic-property id) and property lists of
  (name index, type, value) triplets, then dynamic properties.
* cell 1: empty.
* cells 2 .. end-k: the saved property values.  A type-1 property with value
  v is stored in cell ``2 + v``.
* the trailing cells: class-alias metadata (v3+), an unknown region (v4) and
  each class's default property values.  MATLAB omits properties equal to
  the default, so the defaults are merged in first.

The layout follows MatFileHandler (github.com/mahalex/MatFileHandler, C#,
SubsystemDataReader.cs) and mat-io (github.com/foreverallama/matio, Python,
matio/subsystem/subsys.py).  Parsing is plain Python plus scipy's MAT5 element
reader (the private ``scipy.io.matlab._mio5.MatFile5Reader``).  This module
needs only numpy, scipy and pandas.

Conversions:
    table       -> pandas.DataFrame.  The columns keep the MATLAB variable
                   names.  An N-by-k variable is split into name_1..name_k.
                   VariableUnits, VariableDescriptions and Description go
                   into ``df.attrs``.
    categorical -> pandas.Categorical, or str when categorical="str".
    string      -> str, or an object array of str.
    other MCOS  -> MCOSObject(classname, props), not converted.  A table
                   column of such a class (datetime, duration ...) raises
                   MCOSError.
    cellstr     -> object column of Python str.
Not handled: v7.3 (HDF5) MAT files (NotImplementedError).

Public API:
    load_mat_tables(path) -> dict[str, DataFrame]   # MATLAB tables only
    load_mat(path)        -> dict[str, object]      # every variable, decoded

CLI:  python3 -I mcos_table.py FILE.mat [--rows N]
"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.io.matlab import MatlabOpaque

try:  # scipy >= 1.8 keeps the MAT5 reader implementation in a private module
    from scipy.io.matlab._mio5 import MatFile5Reader
except ImportError:  # pragma: no cover - very old scipy
    from scipy.io.matlab.mio5 import MatFile5Reader

__all__ = ["load_mat_tables", "load_mat", "MCOSObject", "MCOSError"]

MCOS_MAGIC = 0xDD000000
_HEADER_BYTES = 128
_FILEWRAPPER_VERSIONS = (2, 3, 4)
_READER_OPTS = dict(
    mat_dtype=True,  # return arrays in their MATLAB class (double -> float64)
    squeeze_me=False,  # keep 2-D shapes; the metadata parsing relies on them
    chars_as_strings=True,
    struct_as_record=True,
    verify_compressed_data_integrity=True,
)


class MCOSError(ValueError):
    """The file does not follow the expected MAT / MCOS layout."""


@dataclass
class MCOSObject:
    """An MCOS object whose class this module does not convert."""

    classname: str
    props: dict = field(default_factory=dict)

    def __repr__(self) -> str:
        return f"MCOSObject({self.classname!r}, props={sorted(self.props)})"


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _as_text(x: Any) -> str:
    """Decode a scipy char value (bytes, str, or str array) to str."""
    if isinstance(x, bytes):
        return x.decode("latin1")
    if isinstance(x, str):
        return str(x)  # also turns np.str_ into str
    if isinstance(x, np.ndarray):
        if x.size == 0:
            return ""
        if x.dtype.kind in "US":
            if x.size == 1:
                v = x.item()
                return v.decode("latin1") if isinstance(v, bytes) else str(v)
            return "\n".join(_as_text(v) for v in x.ravel(order="F"))
        if x.dtype == object and x.size == 1:
            return _as_text(x.item())
    raise MCOSError(f"expected a char value, got {type(x).__name__} {getattr(x, 'dtype', '')}")


def _scalar(x: Any) -> Any:
    a = np.asarray(x)
    if a.size != 1:
        raise MCOSError(f"expected a scalar, got shape {a.shape}")
    return a.reshape(-1)[0].item() if a.dtype != object else _scalar(a.reshape(-1)[0])


def _cellstr(x: Any) -> list[str]:
    """Cell array of char (any shape, MATLAB column-major order) -> list[str]."""
    if x is None:
        return []
    a = np.asarray(x)
    if a.size == 0:
        return []
    # cell of char -> one str per cell; a char matrix gives one str per row
    return [_as_text(v) for v in a.ravel(order="F")]


def _is_reference(v: np.ndarray) -> bool:
    """True for a uint32 MCOS reference [magic, ndims, dims, ids, class]."""
    if v.dtype != np.uint32 or v.ndim != 2 or v.shape[1] != 1 or v.shape[0] < 5:
        return False
    if int(v[0, 0]) != MCOS_MAGIC:
        return False
    nd = int(v[1, 0])
    if nd < 2 or v.shape[0] < 3 + nd:
        return False
    nobj = int(np.prod(v[2 : 2 + nd, 0].astype(np.int64)))
    return v.shape[0] == 3 + nd + nobj


# --------------------------------------------------------------------------
# file level
# --------------------------------------------------------------------------
def _read_variables(path: str | os.PathLike):
    """Return (byte_order, [(name, value)], raw_subsystem or None)."""
    with open(path, "rb") as f:
        head = f.read(_HEADER_BYTES)
        if len(head) < _HEADER_BYTES:
            raise MCOSError("file too short for a MAT-file header")
        if head[:6] != b"MATLAB" or head[126:128] not in (b"IM", b"MI"):
            raise MCOSError("not a MAT-file v5/v6/v7 (unknown header)")
        bo = "<" if head[126:128] == b"IM" else ">"
        version = int.from_bytes(head[124:126], "little" if bo == "<" else "big")
        if version == 0x0200:
            raise NotImplementedError("MAT v7.3 (HDF5) file; this reader handles v7 only")
        if version != 0x0100:
            raise MCOSError(f"unexpected MAT version field 0x{version:04x}")
        f.seek(0, os.SEEK_END)
        end = f.tell()
        f.seek(_HEADER_BYTES)
        rd = MatFile5Reader(f, byte_order=bo, **_READER_OPTS)
        rd.initialize_read()
        variables, subsystem = [], None
        while end - f.tell() >= 8:
            hdr, next_pos = rd.read_var_header()
            if hdr.name == b"":  # unnamed variable = subsystem (keep raw bytes)
                subsystem = rd.read_var_array(hdr, process=False)
            else:
                val = rd.read_var_array(hdr, process=True)
                if hdr.name is None:  # opaque: the name is the first string
                    name = _as_text(val[0]["s0"])
                else:
                    name = hdr.name.decode("latin1")
                variables.append((name, val))
            f.seek(next_pos)
    return bo, variables, subsystem


class _Subsystem:
    """Parsed FileWrapper__ data with lazy, cached object construction."""

    def __init__(self, raw: np.ndarray, categorical: str = "category"):
        self.categorical = categorical
        ss = np.ascontiguousarray(raw).tobytes()
        if len(ss) < 16 or ss[2:4] not in (b"IM", b"MI"):
            raise MCOSError("subsystem data has no MAT stream header")
        self.bo = "<" if ss[2:4] == b"IM" else ">"
        stream = io.BytesIO(ss)
        rd = MatFile5Reader(stream, byte_order=self.bo, **_READER_OPTS)
        rd.initialize_read()
        stream.seek(8)
        hdr, _ = rd.read_var_header()
        top = rd.read_var_array(hdr, process=True)
        if top.dtype.names is None or "MCOS" not in top.dtype.names:
            raise MCOSError(f"subsystem struct has no MCOS field (fields: {top.dtype.names})")
        fw = top[0, 0]["MCOS"]
        if not isinstance(fw, MatlabOpaque) or _as_text(fw[0]["s2"]) != "FileWrapper__":
            raise MCOSError("MCOS subsystem entry is not a FileWrapper__ object")
        cells = np.asarray(fw[0]["arr"], dtype=object).reshape(-1)
        self._parse_metadata(np.asarray(cells[0]))
        k = {2: 1, 3: 2, 4: 3}[self.version]
        self.saved = cells[2:-k]  # property value v lives in cells[2 + v]
        self.defaults = np.asarray(cells[-1], dtype=object).reshape(-1)
        self._cache: dict[int, Any] = {}
        self._building: set[int] = set()

    # ---- metadata -------------------------------------------------------
    def _parse_metadata(self, meta: np.ndarray) -> None:
        if meta.dtype != np.uint8:
            raise MCOSError(f"FileWrapper__ metadata must be uint8, got {meta.dtype}")
        mb = meta.reshape(-1).tobytes()
        i4 = np.dtype(self.bo + "i4")
        self.version = int(np.frombuffer(mb, i4, 1, 0)[0])
        if self.version not in _FILEWRAPPER_VERSIONS:
            raise MCOSError(f"FileWrapper__ version {self.version} not supported")
        nnames = int(np.frombuffer(mb, i4, 1, 4)[0])
        off = [int(o) for o in np.frombuffer(mb, i4, 8, 8)]
        names = [s.decode("utf-8") for s in mb[40 : off[0]].split(b"\x00") if s]
        if len(names) != nnames:
            raise MCOSError(f"names table: expected {nnames} names, found {len(names)}")
        self.names = names

        def region(i: int) -> np.ndarray:
            a, b = off[i], off[i + 1]
            if b <= a:
                return np.zeros(0, dtype=np.int64)
            if b > len(mb):
                raise MCOSError("metadata region beyond end of metadata")
            return np.frombuffer(mb, i4, (b - a) // 4, a).astype(np.int64)

        classes = region(0).reshape(-1, 4)
        self.classnames: list[str | None] = [None]
        for ns_idx, name_idx, _, _ in classes[1:]:
            cname = names[name_idx - 1]
            self.classnames.append(f"{names[ns_idx - 1]}.{cname}" if ns_idx else cname)
        self.saveobj_props = self._property_blocks(region(1))
        self.objects = region(2).reshape(-1, 6)
        self.object_props = self._property_blocks(region(3))
        self.dynprops = self._id_blocks(region(4)) if self.version >= 3 else []

    @staticmethod
    def _property_blocks(a: np.ndarray) -> list[np.ndarray]:
        """[n, (name, type, value) * n, pad to 8 bytes] repeated; block 0 is empty."""
        blocks, pos = [], 0
        while pos < len(a):
            n = int(a[pos])
            if n < 0 or pos + 1 + 3 * n > len(a):
                raise MCOSError("corrupt property list in FileWrapper__ metadata")
            blocks.append(a[pos + 1 : pos + 1 + 3 * n].reshape(n, 3))
            pos += 1 + 3 * n
            pos += pos % 2
        return blocks

    @staticmethod
    def _id_blocks(a: np.ndarray) -> list[np.ndarray]:
        blocks, pos = [], 0
        while pos < len(a):
            n = int(a[pos])
            if n < 0 or pos + 1 + n > len(a):
                raise MCOSError("corrupt dynamic-property list in FileWrapper__ metadata")
            blocks.append(a[pos + 1 : pos + 1 + n])
            pos += 1 + n
            pos += pos % 2
        return blocks

    # ---- objects --------------------------------------------------------
    def class_defaults(self, class_id: int) -> dict:
        if class_id >= len(self.defaults):
            return {}
        d = self.defaults[class_id]
        if not isinstance(d, np.ndarray) or d.dtype.names is None or d.size == 0:
            return {}
        rec = d.reshape(-1)[0]
        return {n: self.resolve(_copy_value(rec[n])) for n in d.dtype.names}

    def properties(self, obj_id: int) -> tuple[int, dict]:
        if not 0 < obj_id < len(self.objects):
            raise MCOSError(f"object id {obj_id} out of range")
        class_id, _u1, _u2, saveobj_id, props_id, dyn_id = (int(x) for x in self.objects[obj_id])
        props = self.class_defaults(class_id)
        if saveobj_id:
            block = self.saveobj_props[saveobj_id]
        else:
            block = self.object_props[props_id]
        for name_idx, ptype, value in block:
            pname = self.names[name_idx - 1]
            if ptype == 1:  # value is a cell index
                props[pname] = self.resolve(self.saved[value])
            elif ptype == 0:  # value is a name-table index (enum-like text)
                props[pname] = self.names[value - 1]
            elif ptype == 2:  # value is stored inline
                props[pname] = int(value)
            else:
                raise MCOSError(f"unknown property type {ptype} for {pname!r}")
        if dyn_id and dyn_id < len(self.dynprops) and len(self.dynprops[dyn_id]):
            props["__dynamic_properties__"] = [
                self.load_object(int(i)) for i in self.dynprops[dyn_id]
            ]
        return class_id, props

    def load_object(self, obj_id: int, expect_class: int | None = None) -> Any:
        if obj_id == 0:  # deleted handle object
            return None
        if obj_id in self._cache:
            return self._cache[obj_id]
        if obj_id in self._building:
            raise MCOSError(f"cyclic reference to object {obj_id}")
        self._building.add(obj_id)
        try:
            class_id, props = self.properties(obj_id)
            if expect_class is not None and class_id != expect_class:
                raise MCOSError(f"object {obj_id}: class id {class_id} != reference {expect_class}")
            obj = _convert(self.classnames[class_id], props, self)
        finally:
            self._building.discard(obj_id)
        self._cache[obj_id] = obj
        return obj

    def load_reference(self, ref: np.ndarray) -> Any:
        r = ref[:, 0].astype(np.int64)
        nd = int(r[1])
        dims = tuple(int(d) for d in r[2 : 2 + nd])
        ids = r[2 + nd : -1]
        class_id = int(r[-1])
        if not 0 < class_id < len(self.classnames):
            raise MCOSError(f"class id {class_id} out of range")
        if len(ids) == 1:
            return self.load_object(int(ids[0]), class_id)
        out = np.empty(len(ids), dtype=object)
        for i, oid in enumerate(ids):
            out[i] = self.load_object(int(oid), class_id)
        if len(ids) == 0:
            return MCOSObject(self.classnames[class_id], {"__empty_dims__": dims})
        return out.reshape(dims, order="F")

    def resolve(self, v: Any) -> Any:
        """Replace MCOS references inside cells/structs by decoded objects."""
        if not isinstance(v, np.ndarray):
            return v
        if isinstance(v, MatlabOpaque):
            return self.load_opaque(v)
        if v.dtype == np.uint32:
            return self.load_reference(v) if _is_reference(v) else v
        if v.dtype.names is not None:  # struct array
            for name in v.dtype.names:
                col = v[name]
                for idx in np.ndindex(v.shape):
                    x = col[idx]
                    if isinstance(x, np.ndarray) and (x.dtype == object or x.dtype == np.uint32
                                                      or x.dtype.names is not None):
                        col[idx] = self.resolve(x)
            return v
        if v.dtype == object:  # cell array
            if v.flags.c_contiguous:
                flat = v.reshape(-1)  # a view, so assignments reach v
            elif v.flags.f_contiguous:
                flat = v.T.reshape(-1)
            else:  # pragma: no cover - scipy always returns contiguous cells
                for idx in np.ndindex(v.shape):
                    v[idx] = self.resolve(v[idx])
                return v
            for i in range(flat.size):
                x = flat[i]
                if isinstance(x, np.ndarray) and (x.dtype == object or x.dtype == np.uint32
                                                  or x.dtype.names is not None):
                    flat[i] = self.resolve(x)
            return v
        return v

    def load_opaque(self, op: MatlabOpaque) -> Any:
        rec = op.reshape(-1)[0]
        type_system, classname = _as_text(rec["s1"]), _as_text(rec["s2"])
        if type_system != "MCOS":
            return MCOSObject(f"{type_system}:{classname}", {"raw": rec["arr"]})
        ref = np.asarray(rec["arr"])
        if not _is_reference(ref):
            raise MCOSError(f"opaque {classname!r}: malformed MCOS reference")
        class_id = int(ref[-1, 0])
        if not 0 < class_id < len(self.classnames) or self.classnames[class_id] != classname:
            raise MCOSError(f"opaque class {classname!r} does not match subsystem class id {class_id}")
        return self.load_reference(ref)


def _copy_value(x: Any) -> Any:
    return x.copy() if isinstance(x, np.ndarray) and x.dtype.hasobject else x


# --------------------------------------------------------------------------
# class converters
# --------------------------------------------------------------------------
def _convert(classname: str | None, props: dict, ss: _Subsystem) -> Any:
    if classname == "table":
        return _table_to_frame(props)
    if classname == "categorical":
        return _categorical(props, ss.categorical)
    if classname == "string":
        return _string(props, ss.bo)
    return MCOSObject(classname or "?", props)


def _categorical(props: dict, mode: str) -> Any:
    codes = np.asarray(props["codes"])
    names = _cellstr(props.get("categoryNames"))
    ordered = bool(_scalar(props.get("isOrdinal", False)))
    flat = codes.reshape(-1, order="F").astype(np.int64) - 1  # MATLAB 0 = <undefined>
    if flat.size and (flat.max() >= len(names) or flat.min() < -1):
        raise MCOSError("categorical codes outside the category list")
    cat = pd.Categorical.from_codes(flat, categories=names, ordered=ordered)
    if mode == "str":
        out = np.asarray(cat.astype(object), dtype=object)
        out[flat < 0] = None
        return out.reshape(codes.shape, order="F") if codes.ndim > 1 and min(codes.shape) > 1 else out
    if codes.ndim > 1 and min(codes.shape) > 1:  # matrix categorical: keep the shape
        return np.asarray(cat.astype(object), dtype=object).reshape(codes.shape, order="F")
    return cat


def _string(props: dict, bo: str) -> Any:
    data = np.asarray(props.get("any", np.zeros((0, 0), np.uint64))).reshape(-1)
    if data.size == 0:
        return ""
    data = data.astype(np.uint64)
    if int(data[0]) != 1:
        raise MCOSError(f"string object version {int(data[0])} not supported")
    nd = int(data[1])
    dims = tuple(int(d) for d in data[2 : 2 + nd])
    n = int(np.prod(dims))
    counts = data[2 + nd : 2 + nd + n]
    payload = data[2 + nd + n :].astype(bo + "u8").tobytes()
    enc = "utf-16-le" if bo == "<" else "utf-16-be"
    out, pos = np.empty(n, dtype=object), 0
    for i, c in enumerate(counts):
        if int(c) == 0xFFFFFFFFFFFFFFFF:  # <missing>
            out[i] = None
            continue
        nbytes = 2 * int(c)
        out[i] = payload[pos : pos + nbytes].decode(enc)
        pos += nbytes
    return out[0] if n == 1 else out.reshape(dims, order="F")


def _object_column(values: list) -> np.ndarray:
    out = np.empty(len(values), dtype=object)
    out[:] = values
    return out


def _cell_column(col: np.ndarray) -> np.ndarray:
    """N-element cell column -> object array (str for char cells)."""
    vals = []
    for x in col:
        if isinstance(x, np.ndarray) and x.dtype.kind in "US":
            vals.append(_as_text(x))
        else:
            vals.append(x)
    return _object_column(vals)


def _column(name: str, col: Any, nrows: int):
    """Yield (column name, 1-D data) pairs for one MATLAB table variable."""
    if isinstance(col, pd.Categorical):
        if len(col) != nrows:
            raise MCOSError(f"column {name!r}: {len(col)} rows, table has {nrows}")
        yield name, col
        return
    if isinstance(col, pd.DataFrame):  # nested table
        if len(col) != nrows:
            raise MCOSError(f"column {name!r}: nested table rows {len(col)} != {nrows}")
        for sub in col.columns:
            yield f"{name}.{sub}", col[sub].to_numpy()
        return
    if isinstance(col, str) and nrows == 1:
        yield name, _object_column([col])
        return
    if not isinstance(col, np.ndarray):
        cls = getattr(col, "classname", type(col).__name__)
        raise MCOSError(f"column {name!r}: MATLAB class {cls!r} is not supported")
    if col.ndim == 1:  # char matrix (one str per row) or an already 1-D column
        if col.shape[0] != nrows:
            raise MCOSError(f"column {name!r}: {col.shape[0]} rows, table has {nrows}")
        if col.dtype.kind in "US":
            yield name, _object_column([str(x) for x in col])
        elif col.dtype == object:
            yield name, _cell_column(col)
        else:
            yield name, col
        return
    if col.shape[0] != nrows:
        raise MCOSError(f"column {name!r}: shape {col.shape}, table has {nrows} rows")
    width = int(np.prod(col.shape[1:]))
    arr = col.reshape(nrows, width, order="F")
    names = [name] if width == 1 else [f"{name}_{j + 1}" for j in range(width)]
    for j, cname in enumerate(names):
        c = arr[:, j]
        if c.dtype.names is not None:  # struct column -> dicts
            c = _object_column([{k: c[i][k] for k in c.dtype.names} for i in range(nrows)])
        elif c.dtype == object:
            c = _cell_column(c)
        elif c.dtype.kind in "US":
            c = _object_column([str(x) for x in c])
        yield cname, np.ascontiguousarray(c)


def _table_to_frame(props: dict) -> pd.DataFrame:
    for key in ("data", "varnames", "nrows"):
        if key not in props:
            raise MCOSError(f"table object without {key!r} property (props: {sorted(props)})")
    data = np.asarray(props["data"], dtype=object).reshape(-1, order="F")
    tprops = props.get("props")
    trec = tprops.reshape(-1)[0] if isinstance(tprops, np.ndarray) and tprops.dtype.names and tprops.size else None
    tnames = tprops.dtype.names if trec is not None else ()
    varnames = _cellstr(props["varnames"])
    if "useVariableNames2048" in tnames and bool(_scalar(trec["useVariableNames2048"])):
        varnames = _cellstr(trec["VariableNames2048"])  # R2025a+ long names
    nrows = int(_scalar(props["nrows"]))
    nvars = int(_scalar(props["nvars"])) if "nvars" in props else len(varnames)
    if not (len(varnames) == nvars == data.size):
        raise MCOSError(f"table: {len(varnames)} names, nvars={nvars}, {data.size} data cells")
    if "ndims" in props and int(_scalar(props["ndims"])) != 2:
        raise MCOSError("table with ndims != 2")
    columns: dict[str, Any] = {}
    for vname, col in zip(varnames, data):
        for cname, values in _column(vname, col, nrows):
            if cname in columns:
                raise MCOSError(f"duplicate column name {cname!r}")
            columns[cname] = pd.Series(values, dtype=values.dtype if isinstance(values, np.ndarray) else None,
                                       copy=False)
    df = pd.DataFrame(columns, copy=False) if columns else pd.DataFrame(index=range(nrows))
    rownames = _cellstr(props.get("rownames"))
    if rownames:
        if len(rownames) != nrows:
            raise MCOSError(f"table: {len(rownames)} row names for {nrows} rows")
        df.index = pd.Index(rownames, dtype=object)
    attrs: dict[str, Any] = {"matlab_class": "table", "variable_names": varnames}
    if trec is not None:
        for key in ("Description",):
            if key in tnames:
                attrs[key] = _as_text(trec[key]) if np.asarray(trec[key]).size else ""
        for key in ("VariableUnits", "VariableDescriptions"):
            if key in tnames:
                vals = _cellstr(trec[key])
                attrs[key] = dict(zip(varnames, vals)) if len(vals) == nvars else {}
        if "DimensionNames" in tnames:
            attrs["DimensionNames"] = _cellstr(trec["DimensionNames"])
        if "versionSavedFrom" in tnames:
            attrs["table_version"] = float(_scalar(trec["versionSavedFrom"]))
        if "UserData" in tnames and np.asarray(trec["UserData"]).size:
            attrs["has_UserData"] = True
    df.attrs.update(attrs)
    return df


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def _simplify(v: Any) -> Any:
    """Plain MATLAB value -> Python: char -> str, 1x1 -> scalar, cell -> list,
    1x1 struct -> dict.  Decoded objects (DataFrame, Categorical ...) pass."""
    if not isinstance(v, np.ndarray):
        return v
    if v.dtype.kind in "US":
        if v.size <= 1:
            return _as_text(v)
        return [_as_text(x) for x in v.ravel(order="F")]
    if v.dtype.names is not None:
        recs = [{k: _simplify(r[k]) for k in v.dtype.names} for r in v.ravel(order="F")]
        return recs[0] if len(recs) == 1 else recs
    if v.dtype == object:
        items = [_simplify(x) for x in v.ravel(order="F")]
        return items if v.ndim <= 1 or min(v.shape) <= 1 else np.array(items, dtype=object).reshape(v.shape, order="F")
    if v.size == 1:
        return v.reshape(-1)[0].item()
    return v.reshape(-1) if v.ndim <= 1 or min(v.shape) <= 1 else v


def load_mat(path: str | os.PathLike, categorical: str = "category",
             simplify: bool = True) -> dict[str, Any]:
    """Load every variable of a v7 MAT file and decode MCOS objects.

    Tables become DataFrames, categoricals pandas.Categorical (or str arrays
    with ``categorical="str"``), strings str.  With ``simplify=True`` plain
    variables are turned into Python values (char -> str, 1x1 -> scalar,
    cell -> list, struct -> dict, vectors -> 1-D arrays); with
    ``simplify=False`` they come back as scipy returns them with
    ``mat_dtype=True, squeeze_me=False``.
    """
    if categorical not in ("category", "str"):
        raise ValueError("categorical must be 'category' or 'str'")
    _, variables, raw_ss = _read_variables(path)
    ss = _Subsystem(raw_ss, categorical) if raw_ss is not None else None
    out: dict[str, Any] = {}
    for name, val in variables:
        if isinstance(val, MatlabOpaque):
            if ss is None:
                raise MCOSError(f"variable {name!r} is an opaque object but the file has no subsystem")
            val = ss.load_opaque(val)
        elif ss is not None:
            val = ss.resolve(val)
        out[name] = _simplify(val) if simplify else val
    return out


def load_mat_tables(path: str | os.PathLike, categorical: str = "category") -> dict[str, pd.DataFrame]:
    """Return {variable name: DataFrame} for every MATLAB ``table`` in *path*.

    Numeric columns keep their MATLAB class (double -> float64, logical ->
    bool, intN -> intN), cellstr/char columns are object columns of str and
    categorical columns are pandas ``category`` (or str with
    ``categorical="str"``).  Table metadata (units, descriptions) is in
    ``df.attrs``.  Variables that are not tables (e.g. the scalar trial
    metadata in the Camargo ``conditions`` files) are not returned; use
    :func:`load_mat` to get them.  A file without any table gives ``{}`` and
    a warning.
    """
    allvars = load_mat(path, categorical=categorical, simplify=False)
    tables = {k: v for k, v in allvars.items() if isinstance(v, pd.DataFrame)}
    if not tables:
        warnings.warn(f"{os.fspath(path)}: no MATLAB table in file (variables: {sorted(allvars)})",
                      stacklevel=2)
    return tables


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------
def describe(df: pd.DataFrame, rows: int = 5) -> str:
    lines = [f"shape: {df.shape[0]} rows x {df.shape[1]} columns"]
    if "Header" in df.columns and len(df) > 1 and df["Header"].dtype.kind == "f":
        dt = np.diff(df["Header"].to_numpy())
        med = float(np.median(dt))
        if med > 0:
            lines.append(f"Header: {df['Header'].iloc[0]:.4f} .. {df['Header'].iloc[-1]:.4f}, "
                         f"median dt {med:.6g} -> {1.0 / med:.4g} Hz")
    lines.append("columns / dtypes:")
    for c in df.columns:
        lines.append(f"  {c!s:<32} {df[c].dtype}")
    units = df.attrs.get("VariableUnits") or {}
    if any(units.values()):
        lines.append("units: " + ", ".join(f"{k}={v}" for k, v in units.items() if v))
    for c in df.columns:
        if df[c].dtype.kind not in "biufc":
            try:
                vc = df[c].astype(object).value_counts(dropna=False)
            except TypeError:  # unhashable cell contents
                lines.append(f"non-numeric {c!r}: unhashable values, e.g. {df[c].iloc[0]!r:.80}")
                continue
            shown = ", ".join(f"{k!r}:{v}" for k, v in vc.head(12).items())
            more = f" ... (+{len(vc) - 12} more)" if len(vc) > 12 else ""
            lines.append(f"non-numeric {c!r}: {len(vc)} distinct: {shown}{more}")
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        lines.append(df.head(rows).to_string(max_cols=12))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Print MATLAB tables stored in a v7 MAT file.")
    ap.add_argument("files", nargs="+", help="MAT file(s)")
    ap.add_argument("--rows", type=int, default=5, help="rows of head() to print")
    ap.add_argument("--categorical", choices=("category", "str"), default="category")
    args = ap.parse_args(argv)
    status = 0
    for path in args.files:
        t0 = time.perf_counter()
        try:
            variables = load_mat(path, categorical=args.categorical)
        except Exception as exc:  # report and continue with the next file
            print(f"== {path}\nERROR {type(exc).__name__}: {exc}")
            status = 1
            continue
        dt = time.perf_counter() - t0
        size_mb = os.path.getsize(path) / 1e6
        print(f"== {path}  ({size_mb:.2f} MB, loaded in {dt:.3f} s)")
        for name, val in variables.items():
            if isinstance(val, pd.DataFrame):
                print(f"-- variable {name!r}: MATLAB table")
                print(describe(val, args.rows))
            else:
                print(f"-- variable {name!r}: {type(val).__name__} = {val!r:.100}")
    return status


if __name__ == "__main__":
    sys.exit(main())
