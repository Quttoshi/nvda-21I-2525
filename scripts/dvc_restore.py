"""Restore a DVC-tracked file from a local DVC 3 remote (files/md5/xx/yyyy) and verify md5.

Equivalent to `dvc pull` against the packaged remote, without needing dvc in the image.
Usage: python dvc_restore.py <file.dvc> <remote_dir> <dest>
"""
import hashlib
import re
import shutil
import sys
from pathlib import Path

dvc_file, remote, dest = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
md5 = re.search(r"md5:\s*([0-9a-f]{32})", dvc_file.read_text()).group(1)
src = remote / "files" / "md5" / md5[:2] / md5[2:]
dest.parent.mkdir(parents=True, exist_ok=True)
shutil.copyfile(src, dest)
got = hashlib.md5(dest.read_bytes()).hexdigest()
if got != md5:
    sys.exit(f"md5 mismatch: expected {md5}, got {got}")
print(f"restored {dest} (md5 {md5})")
