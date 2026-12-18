"""Run local axe checks on synthetic browser states. No device or patient data required."""
from io import BytesIO

import numpy as np
from PIL import Image

from check_web import ROOT, main, sync_playwright, scan, expect

AXE = ROOT / ".local/a11y/node_modules/axe-core/axe.min.js"


def lum(colors):
    c = np.asarray(colors) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4) @ [.2126, .7152, .0722]


def audit(url):
    problems = set()
    reviews = set()
    total = 0
    ratios = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="msedge")
        page = browser.new_page(reduced_motion="reduce")
        page.goto(url)
        page.evaluate(AXE.read_text(encoding="utf8"))
        page.evaluate("document.fonts.ready")

        def check(label):
            nonlocal total
            for w, h in [(1366, 768), (320, 720)]:
                page.set_viewport_size({"width": w, "height": h})
                page.wait_for_timeout(100)
                total += 1
                if not page.evaluate("document.documentElement.scrollWidth <= innerWidth"):
                    problems.add((label, w, "horizontal overflow"))
                expect(page.get_by_role("heading", level=1)).to_have_count(1)
                for selector in [".eyebrow", ".copy h1", ".copy em", ".drop > h2", ".drop > p", ".export > h2", ".export > p", ".export > label"]:
                    node = page.locator(selector).first
                    if not node.is_visible():
                        continue
                    # Measure rendered gradients under the text at the tested viewport.
                    rgb = node.evaluate("n => getComputedStyle(n).color.match(/[0-9]+/g).slice(0,3).map(Number)")
                    node.scroll_into_view_if_needed()
                    box = node.bounding_box()
                    old = node.evaluate("n => n.style.visibility")
                    node.evaluate("n => n.style.visibility = 'hidden'")
                    try:
                        pixels = np.asarray(Image.open(BytesIO(page.screenshot(clip=box))).convert("RGB"))
                    finally:
                        node.evaluate("(n, old) => n.style.visibility = old", old)
                    # Sample the bright end of the rendered background distribution.
                    ratio = float((lum(rgb)+.05)/(np.max(lum(pixels))+.05))
                    if ratio < (3 if selector in (".copy h1", ".copy em") else 4.5):
                        problems.add((label, selector, f"low contrast at {w}"))
                    ratios.append((round(ratio,2),selector,w))
                results = page.evaluate("""async () => {
                  const result = await axe.run(document, {
                    runOnly: {type:'tag',values:['wcag2a','wcag2aa','wcag21a','wcag21aa','best-practice']},
                    resultTypes:['violations','incomplete']});
                  return ['violations','incomplete'].map(type =>
                    result[type].map(r => [r.id, r.nodes.slice(0,3).map(n=>n.target.join(' ')).join(', ')]));
                }""")
                for issue, target in results[0]:
                    problems.add((label, issue, target))
                reviews.update((issue,target) for issue,target in results[1])

        check("home")
        page.goto(url+"#analyze")
        upload = page.locator('input[type="file"]').first
        expect(upload).to_be_attached()
        check("upload")
        upload.set_input_files(scan(1))
        page.get_by_role("button", name="Analyze scan", exact=True).click()
        expect(page.locator(".summary")).to_be_visible(timeout=25000)
        page.get_by_role("button", name="Graph", exact=True).click()
        check("review")
        page.get_by_role("button", name="Checklist", exact=True).click()
        check("checklist")
        page.get_by_role("button", name="Save assessment", exact=True).click()
        page.get_by_role("link", name="Open history").click()
        expect(page.locator(".history-row")).to_be_visible()
        check("history")
        page.goto(url+"#research")
        expect(page.locator("#transfer")).to_be_visible()
        check("lab")
        browser.close()
    print("Lowest sampled contrast", sorted(ratios)[:5])
    print(total, "states. Manual review:", sorted(reviews))
    for problem in sorted(problems, key=str):
        print(*problem)
    if problems:
        raise SystemExit("Accessibility findings require review")


if __name__ == "__main__":
    main(audit)
