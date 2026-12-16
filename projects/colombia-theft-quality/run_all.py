"""Run the full pipeline: fetch -> standardize -> validate -> load -> report -> site."""
import sys
import time

from src import build_site, db, fetch_data, report, standardize, validate


def main() -> None:
    refresh = "--refresh" in sys.argv
    steps = [("fetch", lambda: fetch_data.main(refresh)), ("standardize", standardize.main),
             ("validate", validate.main), ("load", db.main), ("report", report.main),
             ("site", build_site.build)]
    if "--skip-fetch" in sys.argv:  # the tests run on committed fixtures
        steps = steps[1:]
    for name, fn in steps:
        t = time.time()
        print(f"\n=== {name} ===")
        fn()
        print(f"[{name}] done in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
