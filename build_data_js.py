"""Wrap the app's JSON data files as small .js files so index.html also works when
opened straight from disk (file://), where browsers block fetch() of local files.

    python build_data_js.py ../site/data
"""
import sys
from pathlib import Path

FILES = {"model.json": "DUST_MODEL", "series.json": "DUST_SERIES", "terrain.json": "DUST_TERRAIN"}


def main(data_dir="../site/data"):
    d = Path(data_dir)
    for name, var in FILES.items():
        src = d / name
        if not src.exists():
            print(f"skip {src} (missing)")
            continue
        out = src.with_suffix(".js")
        out.write_text(f"window.{var} = {src.read_text()};\n")
        print(f"wrote {out}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
