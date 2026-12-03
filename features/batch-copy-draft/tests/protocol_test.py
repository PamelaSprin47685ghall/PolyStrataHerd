"""Exercise the module loader in the actual strata-poly image without loading weights."""

import os
import subprocess
import sys


def help_with(selection):
    env = {**os.environ, "HERD_MODULES": selection, "HERD_SEAM_TRACE": "1"}
    env.pop("HERD_NO_AUTOLOAD", None)
    return subprocess.run([sys.argv[1], "--help"], env=env, capture_output=True, text=True, timeout=8)


def main():
    plain = help_with("none")
    copy = help_with("batch-copy-draft")
    assert plain.returncode == copy.returncode == 2, (plain.stderr, copy.stderr)
    assert "no seams in this image; nothing to install" in plain.stderr, plain.stderr
    assert "batch-copy-draft.step" in copy.stderr and "batch-copy-draft.generate" in copy.stderr, copy.stderr
    assert plain.stdout == copy.stdout == ""
    assert plain.stderr[plain.stderr.index("usage:"):] == copy.stderr[copy.stderr.index("usage:"):]
    unknown = help_with("batch-copy-draft-missing")
    assert unknown.returncode != 2 and "batch-copy-draft-missing" in unknown.stderr, unknown.stderr


if __name__ == "__main__":
    main()
