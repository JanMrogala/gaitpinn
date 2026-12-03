#!/usr/bin/env python3
"""Data access for the Camargo et al. 2021 lower-limb dataset (no physics).

Layout (read-only, untrusted downloaded data):
    RAW/<ABxx>/<ABxx>/<date>/<mode>/<sensor>/<stem>.mat    mode in MODES
    RAW/<ABxx>/<ABxx>/osimxml/<ABxx>.osim (AB07: ab07.osim), idsetup.xml
    META = .../camargo_raw/meta/SubjectInfo.mat
RAW can be overridden with the environment variable CAMARGO_RAW.

Decoding.  The MATLAB table files are read with mcos_table.load_mat (not modified).  That
decoder needs scipy < 1.17 (it reads the MatlabOpaque fields s0/s1/s2/arr, which scipy 1.17
renamed).  In the OpenSim env camargo_osim (scipy 1.18) it fails, so the first failure switches
this module to a subprocess backend: the same decoder runs under $CAMARGO_MAT_PYTHON (default
the base anaconda python, scipy 1.16), isolated (-I), as `camargo_io.py --decode-mat FILE...`
from this directory, and returns every variable of every file in one npz on stdout (tables as
columns, metadata as JSON).  One subprocess decodes all files of a trial.  This is the decoder
configuration validated in notes/decoder_report.md.  Optional on-disk cache of decoded trials:
environment variable CAMARGO_IO_CACHE (a directory; off by default).

Public API
    SUBJECTS, MODES, subject_dir(ab), date_dir(ab), model_path(ab), subject_info(),
    list_trials(ab, mode), load_trial(ab, mode, stem), labels_on(t200, labels_df),
    speed_on(t200, speed_df), decode_mat(paths)
"""
from __future__ import annotations

import sys, os  # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir

import functools  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("CAMARGO_RAW",
                     "/path/to/pinn_feasibility/camargo_raw/extract")
META_PATH = "/path/to/pinn_feasibility/camargo_raw/meta/SubjectInfo.mat"
MAT_PYTHON_DEFAULT = "python3"

SUBJECTS = ["AB06", "AB07", "AB08", "AB09", "AB10", "AB11", "AB12", "AB13", "AB14", "AB15",
            "AB16", "AB17", "AB18", "AB19", "AB20", "AB21", "AB23", "AB24", "AB25", "AB27",
            "AB28", "AB30"]
MODES = ("treadmill", "levelground", "ramp", "stair")
REQUIRED_SENSORS = ("ik", "id", "fp", "markers", "conditions")
TABLE_SENSORS = ("ik", "id", "fp", "markers", "gcRight", "gcLeft")
RAMP_INCLINES = (5.2, 7.795, 9.207, 10.989, 12.416, 18.0)   # ramp_1 .. ramp_6 [deg]
STAIR_HEIGHTS = (4.0, 5.0, 6.0, 7.0)                         # stair_1 .. stair_4 [in]

__all__ = ["SUBJECTS", "MODES", "subject_dir", "date_dir", "model_path", "subject_info",
           "list_trials", "load_trial", "labels_on", "speed_on", "decode_mat", "parse_stem"]


# --------------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------------
def _check_subject(ab: str) -> str:
    if ab not in SUBJECTS:
        raise ValueError(f"unknown subject {ab!r}; expected one of {SUBJECTS}")
    return ab


def subject_dir(ab: str) -> str:
    """RAW/<ab>/<ab>."""
    return os.path.join(RAW, _check_subject(ab), ab)


@functools.lru_cache(maxsize=None)
def date_dir(ab: str) -> str:
    """The single session-date directory of a subject (differs per subject; found by listing)."""
    sd = subject_dir(ab)
    dates = sorted(d for d in os.listdir(sd)
                   if d != "osimxml" and os.path.isdir(os.path.join(sd, d)))
    if len(dates) != 1:
        raise RuntimeError(f"{sd}: expected one date directory, found {dates}")
    return os.path.join(sd, dates[0])


@functools.lru_cache(maxsize=None)
def model_path(ab: str) -> str:
    """Scaled OpenSim model of the subject (case-insensitive <ab>.osim in osimxml/)."""
    od = os.path.join(subject_dir(ab), "osimxml")
    hits = sorted(f for f in os.listdir(od) if f.lower() == ab.lower() + ".osim")
    if len(hits) != 1:
        raise RuntimeError(f"{od}: expected one {ab}.osim (any case), found {hits}")
    return os.path.join(od, hits[0])


def mode_dir(ab: str, mode: str) -> str:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
    return os.path.join(date_dir(ab), mode)


def list_trials(ab: str, mode: str) -> list[str]:
    """Sorted trial stems that have ik, id, fp, markers and conditions files."""
    md = mode_dir(ab, mode)
    sets = []
    for s in REQUIRED_SENSORS:
        d = os.path.join(md, s)
        names = os.listdir(d) if os.path.isdir(d) else []
        sets.append({f[:-4] for f in names if f.endswith(".mat")})
    return sorted(set.intersection(*sets))


_STEM_RE = re.compile(r"^(?P<mode>[A-Za-z]+)_(?P<cond>\d+)_(?P<lead>[rlRL])_(?P<rep>\d+)_(?P<seg>\d+)$")
_LG_RE = re.compile(r"^levelground_(?P<turn>cw|ccw)_(?P<speed>[a-z]+)_(?P<rep>\d+)_(?P<seg>\d+)$",
                    re.IGNORECASE)
_TM_RE = re.compile(r"^treadmill_(?P<rep>\d+)_(?P<seg>\d+)$", re.IGNORECASE)


def parse_stem(stem: str) -> dict:
    """Fields encoded in a file stem: <mode>_<cond>_<r|l>_<rep>_<seg> (ramp/stair, r/l = leading
    leg; AB09 also has Ramp_2_R_...), levelground_<cw|ccw>_<speed>_<rep>_<seg>, treadmill_<rep>_<seg>."""
    m = _STEM_RE.match(stem)
    if m:
        return dict(stem_mode=m["mode"].lower(), cond=int(m["cond"]), leading_leg=m["lead"].lower(),
                    rep=int(m["rep"]), seg=int(m["seg"]))
    m = _LG_RE.match(stem)
    if m:
        return dict(stem_mode="levelground", turn=m["turn"].lower(), speed=m["speed"].lower(),
                    rep=int(m["rep"]), seg=int(m["seg"]))
    m = _TM_RE.match(stem)
    if m:
        return dict(stem_mode="treadmill", rep=int(m["rep"]), seg=int(m["seg"]))
    return {}


# --------------------------------------------------------------------------------------------
# Decoding (in process when mcos_table works here, else in a scipy<1.17 subprocess)
# --------------------------------------------------------------------------------------------
_BACKEND: str | None = None   # None (untested), "inprocess" or "subprocess"


def _jsonable(v):
    if isinstance(v, (str, bool, int, float)) or v is None:
        return v
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return [_jsonable(x) for x in v.tolist()] if v.dtype.kind not in "fiub" else v.tolist()
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    return repr(v)


def _column_array(s: pd.Series) -> np.ndarray:
    if s.dtype.kind in "fiub":
        return s.to_numpy()
    return np.array(["" if (x is None or (isinstance(x, float) and np.isnan(x))) else str(x)
                     for x in s.tolist()], dtype=str)


def _pack(decoded: list[dict]) -> bytes:
    """Serialise [{var: DataFrame | metadata}] to npz bytes (no pickle)."""
    arrays, meta = {}, []
    for i, d in enumerate(decoded):
        m = {}
        for name, v in d.items():
            if isinstance(v, pd.DataFrame):
                arrays[f"{i}|{name}|__columns__"] = np.array([str(c) for c in v.columns], dtype=str)
                for j, c in enumerate(v.columns):
                    arrays[f"{i}|{name}|{j}"] = _column_array(v[c])
            else:
                m[name] = _jsonable(v)
        meta.append(m)
    arrays["__meta__"] = np.array(json.dumps(meta))
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


def _unpack(blob: bytes) -> list[dict]:
    z = np.load(io.BytesIO(blob), allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    out = [dict(m) for m in meta]
    tables: dict[tuple[int, str], list] = {}
    for key in z.files:
        if key == "__meta__" or not key.endswith("|__columns__"):
            continue
        i, name, _ = key.split("|")
        cols = [str(c) for c in z[key]]
        data = {c: z[f"{i}|{name}|{j}"] for j, c in enumerate(cols)}
        df = pd.DataFrame(data, columns=cols)
        for c in cols:
            if df[c].dtype.kind == "U":
                df[c] = df[c].astype(object)
        tables[(int(i), name)] = df
    for (i, name), df in tables.items():
        out[i][name] = df
    return out


def _decode_subprocess(paths: list[str]) -> list[dict]:
    py = os.environ.get("CAMARGO_MAT_PYTHON", MAT_PYTHON_DEFAULT)
    if not os.path.exists(py):
        raise RuntimeError(f"mcos_table does not work in this interpreter and the fallback "
                           f"interpreter {py} does not exist (set CAMARGO_MAT_PYTHON)")
    cmd = [py, "-I", os.path.join(HERE, "camargo_io.py"), "--decode-mat"] + [os.path.abspath(p) for p in paths]
    res = subprocess.run(cmd, cwd=HERE, capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"decoder subprocess failed ({py}): "
                           f"{res.stderr.decode(errors='replace')[-3000:]}")
    return _unpack(res.stdout)


def decode_mat(paths: list[str]) -> list[dict]:
    """mcos_table.load_mat for each path: {variable: DataFrame | metadata} per file."""
    global _BACKEND
    paths = [os.fspath(p) for p in paths]
    if _BACKEND in (None, "inprocess"):
        try:
            from mcos_table import load_mat
            out = [load_mat(p) for p in paths]
            _BACKEND = "inprocess"
            return out
        except Exception:
            if _BACKEND == "inprocess":
                raise
            _BACKEND = "subprocess"
    return _decode_subprocess(paths)


def _child_main(paths: list[str]) -> int:
    from mcos_table import load_mat
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        decoded = [load_mat(p) for p in paths]
    sys.stdout.buffer.write(_pack(decoded))
    sys.stdout.buffer.flush()
    return 0


# --------------------------------------------------------------------------------------------
# Subject metadata
# --------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def subject_info() -> pd.DataFrame:
    """SubjectInfo.mat as a DataFrame indexed by subject: mass_kg, height_m, age, gender
    (from columns Weight [kg], Height [m], Age, Gender)."""
    d = decode_mat([META_PATH])[0]
    tabs = [v for v in d.values() if isinstance(v, pd.DataFrame)]
    if len(tabs) != 1:
        raise RuntimeError(f"{META_PATH}: expected one table, got {list(d)}")
    t = tabs[0]
    out = pd.DataFrame({"mass_kg": t["Weight"].astype(float).to_numpy(),
                        "height_m": t["Height"].astype(float).to_numpy(),
                        "age": t["Age"].astype(float).to_numpy(),
                        "gender": t["Gender"].astype(str).to_numpy()},
                       index=pd.Index(t["Subject"].astype(str).to_numpy(), name="subject"))
    return out


# --------------------------------------------------------------------------------------------
# Trials
# --------------------------------------------------------------------------------------------
_META_KEYS = ("trialStarts", "trialEnds", "rampIncline", "stairHeight", "turn", "speed",
              "leadingLegStart", "leadingLegStop", "transLegAscent", "transLegDescent",
              "labelError", "trialType")


def _scalar_or_list(v):
    if isinstance(v, list) and len(v) == 1:
        return v[0]
    return v


def _cache_path(ab, mode, stem):
    root = os.environ.get("CAMARGO_IO_CACHE")
    if not root:
        return None
    return os.path.join(root, ab, mode, stem + ".npz")


def _sensor_paths(ab: str, mode: str, stem: str) -> dict[str, str]:
    md = mode_dir(ab, mode)
    out = {}
    for s in TABLE_SENSORS + ("conditions",):
        p = os.path.join(md, s, stem + ".mat")
        if os.path.exists(p):
            out[s] = p
        elif s in REQUIRED_SENSORS:
            raise FileNotFoundError(p)
    return out


def _decode_trial(ab, mode, stem) -> list[dict]:
    paths = _sensor_paths(ab, mode, stem)
    names = list(paths)
    cache = _cache_path(ab, mode, stem)
    if cache and os.path.exists(cache):
        with open(cache, "rb") as fh:
            blob = fh.read()
        dec = _unpack(blob)
        if len(dec) == len(names) + 1 and dec[-1].get("__names__") == names:
            return dict(zip(names, dec[:-1]))
    dec = decode_mat([paths[n] for n in names])
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        tmp = cache + f".tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(_pack(dec + [{"__names__": names}]))
        os.replace(tmp, cache)
    return dict(zip(names, dec))


def load_trial(ab: str, mode: str, stem: str) -> dict:
    """All tables of one trial.

    Returns dict with DataFrames ik, id, fp, markers, gcRight, gcLeft (None if the file is
    missing), labels (conditions 'labels' table; None for treadmill), speed (treadmill
    conditions 'speed' table, Header at 1000 Hz from 0 s; None otherwise), t (ik Header, s),
    label (labels_on(t, labels)), speed_mps (speed_on(t, speed)), and meta: subject, mode,
    stem, condition (e.g. 'ramp_6'), rampIncline [deg], stairHeight [in], leading_leg
    ('r'/'l' from the stem, levelground: leadingLegStart, treadmill: None), trialStarts,
    trialEnds and, when present, turn, speed (levelground string), leadingLegStart/Stop,
    transLegAscent/Descent, labelError, trialType.
    """
    dec = _decode_trial(ab, mode, stem)
    out: dict = {}
    for s in TABLE_SENSORS:
        d = dec.get(s)
        if d is None:
            out[s] = None
            continue
        tabs = [v for v in d.values() if isinstance(v, pd.DataFrame)]
        if len(tabs) != 1:
            raise RuntimeError(f"{ab} {mode} {stem} {s}: expected one table, got {list(d)}")
        out[s] = tabs[0]
    cond = dec["conditions"]
    labels = cond.get("labels") if isinstance(cond.get("labels"), pd.DataFrame) else None
    speed_tab = cond.get("speed") if isinstance(cond.get("speed"), pd.DataFrame) else None
    out["labels"] = labels
    out["speed"] = speed_tab
    st = parse_stem(stem)
    meta = {"subject": ab, "mode": mode, "stem": stem, "rampIncline": np.nan, "stairHeight": np.nan,
            "leading_leg": None, "condition": None}
    for k in _META_KEYS:
        if k in cond and not isinstance(cond[k], pd.DataFrame):
            meta[k] = _scalar_or_list(cond[k])
    if mode in ("ramp", "stair"):
        meta["leading_leg"] = st.get("leading_leg")
        if "cond" in st:
            meta["condition"] = f"{mode}_{st['cond']}"
    elif mode == "levelground":
        lls = meta.get("leadingLegStart")
        meta["leading_leg"] = str(lls).lower() if isinstance(lls, str) else None
        meta["condition"] = "levelground"
    else:
        meta["condition"] = "treadmill"
    for k in ("rampIncline", "stairHeight"):
        try:
            meta[k] = float(meta[k])
        except (TypeError, ValueError):
            meta[k] = np.nan
    out["meta"] = meta
    t = out["ik"]["Header"].to_numpy(dtype=float)
    out["t"] = t
    out["label"] = labels_on(t, labels)
    out["speed_mps"] = speed_on(t, speed_tab)
    return out


def labels_on(t200: np.ndarray, labels_df: pd.DataFrame | None) -> np.ndarray:
    """Label string at each ik time (nearest labels sample); 'treadmill' when labels_df is None."""
    t200 = np.asarray(t200, dtype=float)
    if labels_df is None:
        return np.full(t200.shape, "treadmill", dtype=object)
    th = labels_df["Header"].to_numpy(dtype=float)
    lab = labels_df["Label"].astype(str).to_numpy(dtype=object)
    if th.size == 0:
        return np.full(t200.shape, "", dtype=object)
    j = np.clip(np.searchsorted(th, t200), 1, max(th.size - 1, 1))
    if th.size > 1:
        left = th[j - 1]
        right = th[j]
        j = np.where(np.abs(t200 - left) <= np.abs(right - t200), j - 1, j)
    else:
        j = np.zeros(t200.shape, int)
    return lab[j]


def speed_on(t200: np.ndarray, speed_df: pd.DataFrame | None) -> np.ndarray:
    """Treadmill belt speed [m/s] linearly interpolated to the ik times; NaN without a speed table."""
    t200 = np.asarray(t200, dtype=float)
    if speed_df is None:
        return np.full(t200.shape, np.nan)
    return np.interp(t200, speed_df["Header"].to_numpy(dtype=float),
                     speed_df["Speed"].to_numpy(dtype=float), left=np.nan, right=np.nan)


# --------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--decode-mat":
        return _child_main(argv[1:])
    import argparse
    ap = argparse.ArgumentParser(description="Camargo data access: list or summarise trials")
    ap.add_argument("subject")
    ap.add_argument("mode", nargs="?")
    ap.add_argument("stem", nargs="?")
    a = ap.parse_args(argv)
    print("date dir", date_dir(a.subject), "| model", model_path(a.subject))
    print(subject_info().loc[a.subject].to_dict())
    modes = [a.mode] if a.mode else list(MODES)
    for m in modes:
        st = list_trials(a.subject, m)
        print(f"{m}: {len(st)} trials", st[:3], "...", st[-2:])
    if a.stem:
        tr = load_trial(a.subject, a.mode, a.stem)
        for k in TABLE_SENSORS + ("labels", "speed"):
            v = tr[k]
            print(k, None if v is None else v.shape)
        print("meta", tr["meta"])
        print("labels", dict(zip(*np.unique(tr["label"], return_counts=True))))
        print("speed_mps", np.nanmin(tr["speed_mps"]) if np.isfinite(tr["speed_mps"]).any() else "NaN")
    return 0


if __name__ == "__main__":
    sys.exit(main())
