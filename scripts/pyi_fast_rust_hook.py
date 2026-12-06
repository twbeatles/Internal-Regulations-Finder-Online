# -*- coding: utf-8 -*-
"""PyInstaller runtime hook: make verified fast-anything Rust ports importable in frozen exes.

The app modules load their Rust ports with a ``_fast_anything_load()`` block that
computes ``.fast/lib`` relative to ``__file__``. That relative layout holds in dev
checkouts but not necessarily inside a PyInstaller bundle, where modules run from
the archive and native extensions live under ``sys._MEIPASS``.

The matching spec files bundle ``.fast/lib/*.pyd`` (see ``BINARY`` entries with a
``.fast/lib`` destination, added after the binary exclusion filters) to
``<bundle>/.fast/lib``. When this hook runs at frozen startup it appends that
directory to ``sys.path``, so ``from fa_* import ...`` inside the loader blocks
resolves under ``sys._MEIPASS`` exactly as it does in dev mode.

No-op when not frozen. ``FAST_ANYTHING_DISABLE=1`` handling stays in the app
loader blocks and is unaffected by this hook.
"""

import os
import sys


def _add_frozen_fast_lib():
    meipass = getattr(sys, "_MEIPASS", None)
    if not meipass:
        return False
    lib = os.path.join(meipass, ".fast", "lib")
    if os.path.isdir(lib) and lib not in sys.path:
        sys.path.append(lib)
        return True
    return False


_add_frozen_fast_lib()
