# Screenshot viz pages at given times with headless Edge via Playwright (no browser download).
# python shoot.py OUTDIR 01-suspects:8,36 02-nervous-system:14,40
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
with sync_playwright() as p:
    b = p.chromium.launch(channel="msedge", headless=True)
    pg = b.new_page(viewport={"width": 1920, "height": 1080})
    for spec in sys.argv[2:]:
        name, times = spec.split(":")
        for t in times.split(","):
            pg.goto((HERE / f"{name}.html").as_uri() + f"?t={t}")
            pg.wait_for_timeout(2500)
            pg.screenshot(path=str(out / f"{name}_{t}.png"))
            print("shot", name, t)
    b.close()
