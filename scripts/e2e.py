"""Drives the real UI in Chromium. Usage: python scripts/e2e.py URL MODE_TEXT SHOT_PREFIX"""
import sys

from playwright.sync_api import expect, sync_playwright

url, mode, shot = sys.argv[1], sys.argv[2], sys.argv[3]
problems = []
with sync_playwright() as p:
    b = p.chromium.launch()
    pg = b.new_page(viewport={"width": 1280, "height": 900})
    pg.on("pageerror", lambda e: problems.append(f"pageerror: {e}"))
    pg.on("console", lambda m: m.type == "error" and problems.append(f"console: {m.text[:200]}"))
    pg.goto(url)
    expect(pg.get_by_text(mode)).to_be_visible(timeout=20000)
    expect(pg.get_by_text("Best match")).to_be_visible(timeout=60000)
    pg.screenshot(path=f"{shot}-overview.png", full_page=False)
    pg.get_by_role("link", name="Sandbox").click()
    pg.get_by_role("button", name="Corn common rust (lab)").click()
    expect(pg.locator("h3", has_text="Common rust")).to_be_visible(timeout=60000)
    pg.get_by_role("button", name="Get advice").click()
    expect(pg.get_by_text("Sources cited")).to_be_visible(timeout=30000)
    pg.screenshot(path=f"{shot}-sandbox.png", full_page=True)
    blur = pg.get_by_role("slider", name="Blur")
    blur.focus(); blur.press("End")
    expect(pg.get_by_text("Retake the photo")).to_be_visible(timeout=60000)
    pg.get_by_role("button", name="Reset photo").click()
    expect(pg.get_by_text("Best match")).to_be_visible(timeout=60000)
    pg.locator("input[type=file]").set_input_files(files=[{"name": "n.txt", "mimeType": "text/plain", "buffer": b"nope"}])
    expect(pg.get_by_role("alert")).to_be_visible()
    pg.get_by_role("link", name="Trace").click()
    expect(pg.get_by_text("Attribution grid")).to_be_visible()
    pg.get_by_role("link", name="Data").click()
    expect(pg.locator("tbody tr").first).to_be_visible(timeout=10000)
    with pg.expect_download() as d:
        pg.get_by_role("button", name="Export CSV").click()
    rows = open(d.value.path()).read().splitlines()
    assert len(rows) >= 3, rows
    pg.get_by_role("link", name="Evaluation").click()
    pg.get_by_role("button", name="Field photos").click()
    pg.screenshot(path=f"{shot}-lab.png", full_page=True)
    pg.set_viewport_size({"width": 390, "height": 844})
    for name in ("overview", "sandbox", "trace", "data", "lab"):
        pg.goto(f"{url}/#{name}"); pg.wait_for_timeout(1500)
        w = pg.evaluate("document.documentElement.scrollWidth")
        if w > 392:
            problems.append(f"{name} scrolls sideways at phone width: {w}px")
    pg.goto(f"{url}/#overview"); pg.wait_for_timeout(2500)
    pg.screenshot(path=f"{shot}-phone.png")
    b.close()
print("PASS" if not problems else "ISSUES:\n" + "\n".join(problems))
