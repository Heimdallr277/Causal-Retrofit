"""Explorer and report in headless Chromium: every control works, nothing errors, nothing overflows.
"""

import contextlib
import functools
import http.server
import shutil
import socketserver
import threading

import pytest

from causalretrofit.config import ROOT

sync_api = pytest.importorskip("playwright.sync_api")

DESKTOP = {"width": 1440, "height": 900}
MOBILE = {"width": 390, "height": 844}

CLIPPED_TEXT_JS = """
() => {
  const out = [];
  for (const svg of document.querySelectorAll('.chart svg, #dag')) {
    const r = svg.getBoundingClientRect();
    for (const t of svg.querySelectorAll('text')) {
      const b = t.getBoundingClientRect();
      if (!t.textContent.trim() || b.width === 0) continue;
      if (b.left < r.left - 2 || b.right > r.right + 2 || b.top < r.top - 2 || b.bottom > r.bottom + 2) {
        out.push(`${svg.closest('[id]')?.id || svg.id}: "${t.textContent.slice(0, 40)}"`);
      }
    }
  }
  return out;
}
"""


@pytest.fixture(scope="module")
def base_url():
    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    handler = functools.partial(Quiet, directory=str(ROOT / "site"))
    with socketserver.TCPServer(("127.0.0.1", 0), handler) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        yield f"http://127.0.0.1:{httpd.server_address[1]}"
        httpd.shutdown()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:  # noqa: BLE001 - fall back to a system Chrome
            chrome = shutil.which("google-chrome") or shutil.which("chromium")
            if chrome is None:
                pytest.skip("no Chromium available")
            b = p.chromium.launch(executable_path=chrome)
        yield b
        b.close()


@contextlib.contextmanager
def open_page(browser, url: str, viewport: dict):
    errors: list[str] = []
    page = browser.new_page(viewport=viewport)
    page.on("console", lambda m: errors.append(f"console: {m.text}") if m.type == "error" else None)
    page.on("pageerror", lambda e: errors.append(f"page error: {e}"))
    page.goto(url)
    yield page, errors
    page.close()


def _load_explorer(page):
    page.wait_for_selector("#chart-s3 svg", timeout=20000)
    page.wait_for_timeout(4800)  # let the hero sequence finish


def test_explorer_controls(browser, base_url):
    seg = '{} .seg[data-{}="{}"]'
    steps = [seg.format("#question", "path", p) for p in ("direct", "info", "contagion", "confound")]
    steps += [seg.format("#e0-controls", "cond", c) for c in ("observed", "limited", "unobserved", "rct")]
    steps += [seg.format("#s1-topo", "value", t) for t in ("scale_free", "small_world", "spatial")]
    steps += [seg.format("#s1-est", "value", e)
              for e in ("exposure_regression", "hajek_overall", "saturation_contrast", "diff_in_means")]
    steps += [seg.format("#s1-delta", "value", "1.2")]
    steps += [seg.format("#s2-controls", "value", w) for w in ("null_clean", "information", "contagion")]
    steps += [seg.format("#s3-scen", "value", s)
              for s in ("moderate|scale_free", "strong|spatial", "none|spatial", "moderate|spatial")]
    steps += [seg.format("#s3-budget", "value", b) for b in ("0.2", "0.1")]
    with open_page(browser, base_url + "/index.html", DESKTOP) as (page, errors):
        _load_explorer(page)
        for selector in steps:
            page.click(selector)
            page.wait_for_timeout(250)
        for pressed in ('#s1-delta .seg[data-value="1.2"]', '#s3-budget .seg[data-value="0.1"]'):
            page.wait_for_selector(pressed + '[aria-pressed="true"]', timeout=2000)
        page.fill("#gamma", "0.05")
        page.dispatch_event("#gamma", "input")
        page.check("#s3-naive")
        page.select_option("#sb-strategy", "degree")
        for slider, value in (("#sb-theta", "3"), ("#sb-budget", "15")):
            page.fill(slider, value)
            page.dispatch_event(slider, "input")
        page.wait_for_timeout(1200)
        page.click("#hero-replay")
        page.hover("#chart-s3 svg rect[fill='transparent'] >> nth=1")
        page.wait_for_selector("#tooltip:not([hidden])", timeout=3000)
    assert not errors, errors


def test_explorer_mobile_layout(browser, base_url):
    with open_page(browser, base_url + "/index.html", MOBILE) as (page, errors):
        _load_explorer(page)
        overflow = page.evaluate("document.documentElement.scrollWidth - window.innerWidth")
        clipped = page.evaluate(CLIPPED_TEXT_JS)
    assert overflow <= 1, f"page scrolls sideways by {overflow} px"
    assert not clipped, clipped
    assert not errors, errors


@pytest.mark.parametrize("viewport", [DESKTOP, MOBILE], ids=["desktop", "mobile"])
def test_report(browser, base_url, viewport):
    with open_page(browser, base_url + "/report.html", viewport) as (page, errors):
        page.evaluate("document.querySelectorAll('img').forEach(i => { i.loading = 'eager'; })")
        page.wait_for_load_state("networkidle")
        broken = page.evaluate("[...document.images].filter(i => !(i.complete && i.naturalWidth > 0)).map(i => i.src)")
        figures = page.evaluate("document.querySelectorAll('figure img').length")
        overflow = page.evaluate("document.documentElement.scrollWidth - document.documentElement.clientWidth")
    assert figures == 15 and not broken, broken
    assert overflow <= 1, f"page scrolls sideways by {overflow} px"
    assert not errors, errors
