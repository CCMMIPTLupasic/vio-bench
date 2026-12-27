"""Patch LEAP-VO's CUDA extensions for current torch, as methods/dbafusion/scripts/patch_build.py does for DROID:
`X.type()` -> `X.scalar_type()` in the AT_DISPATCH / DISPATCH_GROUP_AND_FLOATING_TYPES macros, and lietorch's
dispatch.h no longer converts a DeprecatedTypeProperties.   python methods/leapvo/patch_build.py <leapvo repo>"""
import glob
import re
import sys

root = sys.argv[1]
files = glob.glob(f"{root}/main/backend/**/*.c*", recursive=True) + glob.glob(f"{root}/main/backend/**/*.h", recursive=True)
for f in files:
    s = open(f).read()
    n = re.sub(r"(AT_DISPATCH_[A-Z_]+\()(\w+)\.type\(\)", r"\1\2.scalar_type()", s)
    n = re.sub(r"(DISPATCH_GROUP_AND_FLOATING_TYPES\(\s*\w+\s*,\s*)(\w+)\.type\(\)", r"\1\2.scalar_type()", n)
    n = n.replace("at::ScalarType _st = ::detail::scalar_type(the_type);", "at::ScalarType _st = the_type;")
    if n != s:
        open(f, "w").write(n)
        print("patched", f)
