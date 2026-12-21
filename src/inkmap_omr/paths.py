"""Where inkmap finds its models, its work data and, for a few modes, a score project.

Environment (the older E11C_<NAME> / E11_<NAME> spellings are read as well, so a
deploy made before the rename keeps working):

  INKMAP_WORK      work directory: training data, caches and models that are not
                   shipped (default ./work).  Layout: synth/model/<detector>,
                   synth/e11c/model_v4/reader.pt, synth/<data set>/...
  INKMAP_MODELS    shipped models, same layout (default: models/ of this checkout).
                   A model is taken from the work directory when it is there, else
                   from here.
  INKMAP_PROJECT   a score project: the directory with movements.json and
                   orchestra.json and its scripts/ (voices.py, orch_stack.py,
                   editions.py, edition_truth.py).  Only the modes that compare with a
                   project's checked text need it (check --mdir, reader-eval real,
                   reader-real, staves --clefs); they stop with a message without it.
  INKMAP_DEGRADE   directory of degrade.py (photo/scan simulation; default: the copy
                   in third_party/sheetscan)
"""
import os
import sys

PKG = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(PKG, "..", ".."))


def env(name, default=None):
    for pre in ("INKMAP_", "E11C_", "E11_"):
        v = os.environ.get(pre + name)
        if v:
            return v
    return default


WORK = env("WORK") or os.path.abspath("work")
MODELS = env("MODELS") or os.path.join(REPO, "models")
PROJECT = env("PROJECT")


def model(*rel):
    """The path of a model by its place in the work layout, e.g.
    model("synth", "model", "unet_det_N_v9gen2.pt"): the file in the work directory if
    it exists, else the shipped one; the work path when neither exists (for the error
    message)."""
    p = os.path.join(WORK, *rel)
    if os.path.exists(p):
        return p
    q = os.path.join(MODELS, *rel)
    return q if os.path.exists(q) else p


_LISTED = None
_SHA = {}


def verify_model(path):
    """A model file whose path ends with the path of a MODELS.json entry must have that
    entry's sha256 (round 2b, 21 Dec 2026: the vote's head and graph readers are downloaded
    like M9); exits with a message on a mismatch.  Files MODELS.json does not list (a model
    of one's own) and missing files pass (the loader reports those)."""
    global _LISTED
    import hashlib
    import json
    if not path or not os.path.isfile(path):
        return
    if _LISTED is None:
        try:
            with open(os.path.join(MODELS, "MODELS.json"), encoding="utf-8") as f:
                _LISTED = {m["path"]: m["sha256"] for m in json.load(f)["models"]
                           if m.get("sha256")}
        except (OSError, ValueError, KeyError):
            _LISTED = {}
    norm = os.path.abspath(path).replace(os.sep, "/")
    want = next((sha for rel, sha in _LISTED.items() if norm.endswith("/" + rel)), None)
    if want is None:
        return
    if path not in _SHA:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _SHA[path] = h.hexdigest()
    if _SHA[path] != want:
        sys.exit(f"inkmap: {path}: sha256 {_SHA[path]} is not the one models/MODELS.json lists "
                 f"for it ({want}); download the file again (url in MODELS.json)")


def models(spec):
    """A model argument (one file or a comma list): a name that is no existing path is
    looked up as synth/model/NAME, so `--model unet_det_N_v9gen2.pt` works anywhere."""
    return ",".join(p if os.path.exists(p) or p.startswith("ondemand:")
                    else model("synth", "model", p) if os.sep not in p else model(p)
                    for p in spec.split(",") if p)


def project_file(name):
    if not PROJECT:
        sys.exit(f"inkmap: this mode reads {name} of a score project; "
                 "set INKMAP_PROJECT to the project's directory")
    return os.path.join(PROJECT, name)


def project_modules():
    """Make the project's own modules importable (after everything else)."""
    d = os.path.join(project_file("scripts"))
    if d not in sys.path:
        sys.path.append(d)


def degrade():
    """The photo/scan simulation module (sheetscan's bench/degrade.py)."""
    d = env("DEGRADE") or os.path.join(REPO, "third_party", "sheetscan")
    if d not in sys.path:
        sys.path.insert(0, d)
    import degrade as module
    return module


def command(name):
    """The argument list that starts another inkmap command in a new process, also
    under `python -I` and without the package being installed."""
    return [sys.executable, "-I", os.path.join(PKG, "launch.py"), name]
