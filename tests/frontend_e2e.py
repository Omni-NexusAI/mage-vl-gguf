#!/usr/bin/env python3
"""Browser E2E smoke test for the local Mage-VL Studio gateway."""

import os
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = os.environ.get("MAGE_E2E_BASE", "http://127.0.0.1:8080")
VIDEO = Path(os.environ.get("MAGE_E2E_VIDEO", "testdata/video.mp4"))


def main() -> None:
    if not VIDEO.is_file():
        raise SystemExit(f"Set MAGE_E2E_VIDEO to a readable test video (missing: {VIDEO})")
    with sync_playwright() as pw:
        browser = pw.firefox.launch(headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1000})
        errors = []
        page.on("console", lambda msg: errors.append(f"console: {msg.text}") if msg.type == "error" else None)
        page.on("pageerror", lambda exc: errors.append(f"page: {exc}"))

        page.goto(BASE, wait_until="networkidle")
        assert page.get_by_text("Mage‑VL Studio").first.is_visible()
        assert page.locator("#health").inner_text() == "Model ready"
        assert page.locator("#analyze").is_disabled()

        page.locator("#file").set_input_files(str(VIDEO))
        page.locator("#rangebox").wait_for(state="visible")
        assert page.locator("#filename").inner_text() == VIDEO.name
        assert not page.locator("#analyze").is_disabled()
        chooser = []
        page.on("filechooser", lambda item: chooser.append(item))
        page.locator("#player").click(position={"x": 100, "y": 80})
        page.wait_for_timeout(200)
        assert not chooser
        with page.expect_file_chooser():
            page.locator("#uploadButton").click()
        page.locator("details").click()
        assert page.locator("#ctxSize").is_editable()
        assert "RAM" in page.locator("#resourceText").inner_text()

        page.locator("#quality").evaluate("el => { el.value = 2; el.dispatchEvent(new Event('input', {bubbles:true})) }")
        assert page.locator("#qualityName").inner_text() == "Efficient"
        assert page.locator("#sampleInfo").input_value().startswith("160")
        page.locator("#rangeStart").evaluate("el => { el.value = 2; el.dispatchEvent(new Event('input', {bubbles:true})) }")
        page.locator("#rangeEnd").evaluate("el => { el.value = 6; el.dispatchEvent(new Event('input', {bubbles:true})) }")
        page.locator("#staticText").uncheck()
        page.locator("#tokens").fill("24")
        page.locator("#prompt").fill("Describe the visible action briefly.")
        page.locator("#analyze").click()
        page.locator("#result.show").wait_for(timeout=120_000)
        assert page.locator("#stage").inner_text() == "Complete"
        assert len(page.locator("#answer").inner_text().strip()) > 3
        assert page.locator("#metrics.show .metric").count() == 4
        assert page.locator("#gallery .shot").count() > 0

        page.locator('[data-view="highlights"]').click()
        page.locator("#gallery .shot").first.wait_for()
        assert page.locator("#gallery .shot").count() > 0
        page.locator('[data-view="frames"]').click()
        page.locator("#gallery .shot").first.wait_for()
        frame_count = page.locator("#gallery .shot").count()
        assert frame_count > 0
        if page.locator("#loadMore").is_visible():
            page.locator("#loadMore").click()
            assert page.locator("#gallery .shot").count() > frame_count
        first_time = page.locator("#gallery .shot").first.locator("b").inner_text()
        assert "2.00 s" in first_time

        page.locator("#gallery .shot").first.click()
        assert page.locator("#player").evaluate("el => el.currentTime") >= 2
        page.screenshot(path="/tmp/mage-e2e-desktop.png", full_page=True)

        mobile = browser.new_page(viewport={"width": 390, "height": 844})
        mobile.goto(BASE, wait_until="networkidle")
        assert mobile.get_by_text("Mage‑VL Studio").first.is_visible()
        assert mobile.locator(".layout").evaluate("el => getComputedStyle(el).gridTemplateColumns").count("px") == 1
        mobile.screenshot(path="/tmp/mage-e2e-mobile.png", full_page=True)
        browser.close()
        if errors:
            raise AssertionError("Browser errors: " + " | ".join(errors))
        print("E2E PASS: upload, range, quality, inference, metrics, 3 galleries, seek, responsive")


if __name__ == "__main__":
    main()
