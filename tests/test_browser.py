"""The dashboard in a real browser (headless Chromium): both tabs render, with no console errors.

The API tests check the data; these check that the page turns it into content. A page that throws while
rendering can still receive every API answer with a 200, so only a browser catches it.

Runs where Playwright and its Chromium are installed (CI's browser job):
    pip install playwright && python -m playwright install chromium
    python -m pytest -m browser
"""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import requests

from src import config

playwright_api = pytest.importorskip("playwright.sync_api")

ROOT = Path(__file__).resolve().parents[1]
READY_TIMEOUT = 240  # seconds: the first overview replays the agents on every candle size

pytestmark = [
    pytest.mark.browser,
    pytest.mark.timeout(READY_TIMEOUT + 60),  # the first test also waits for the server's first overview
    pytest.mark.skipif(not any(config.RAW_DIR.glob("*.parquet")), reason="no raw snapshot"),
]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    """The app as Render runs it: uvicorn, live sync off, no "Sync now"."""
    port = _free_port()
    env = {**os.environ, "BTC_SYNC": "0", "BTC_ALLOW_SYNC": "0"}
    cmd = [sys.executable, "-m", "uvicorn", "dashboard.app:app", "--host", "127.0.0.1", "--port", str(port)]
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + READY_TIMEOUT
    try:
        while time.time() < deadline:
            try:
                if requests.get(f"{base}/api/overview", timeout=5).json().get("status") == "ready":
                    break
            except requests.RequestException:
                pass
            if proc.poll() is not None:
                pytest.fail(f"server exited: {proc.stderr.read().decode()[-2000:]}")
            time.sleep(1)
        else:
            pytest.fail("the overview never became ready")
        yield base
    finally:
        proc.terminate()
        proc.wait(timeout=20)


@pytest.fixture(scope="module")
def browser():
    with playwright_api.sync_playwright() as p:
        try:
            chromium = p.chromium.launch()
        except playwright_api.Error as exc:
            pytest.skip(f"Chromium is not installed for Playwright: {exc.message.splitlines()[0]}")
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser):
    page = browser.new_page(viewport={"width": 1400, "height": 1000})
    page.errors = []
    page.on("console", lambda m: m.type == "error" and page.errors.append(m.text))
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    yield page
    page.close()


def _open_overview(page, base: str) -> None:
    page.goto(f"{base}/", wait_until="networkidle")
    page.wait_for_selector("#overviewBody:not([hidden])", timeout=60_000)


def _chart_values(page, canvas_id: str) -> int:
    """How many non-empty values the Chart.js chart on this canvas draws (0 when there is no chart)."""
    return page.evaluate(
        """(id) => { const c = Chart.getChart(document.getElementById(id));
             const values = c ? c.data.datasets.flatMap((d) => d.data) : [];
             return values.filter((v) => v !== null && v !== undefined).length; }""",
        canvas_id,
    )


def _series_values(page, canvas_id: str) -> dict[str, int]:
    """label -> how many non-empty bars that series draws."""
    return page.evaluate(
        """(id) => Object.fromEntries(Chart.getChart(document.getElementById(id)).data.datasets
             .map((d) => [d.label, d.data.filter((v) => v !== null && v !== undefined).length]))""",
        canvas_id,
    )


def test_every_tab_renders_with_no_console_errors(page, server):
    _open_overview(page, server)
    # The final pick (docs/15) leads: its verdict, its numbers and its wallet against buy-and-hold.
    assert "Passes" in page.inner_text("#finalHeadline") and "Inkling-2-Mini" in page.inner_text("#finalLead")
    assert page.locator("#finalStats .stat").count() == 5 and page.locator("#finalTable tbody tr").count() == 3
    assert _series_values(page, "finalWallet")["LLM agent"] > 10
    # The earlier multi-agent approach: one verdict card per candle size, with its result, team and numbers.
    cards = page.locator("#verdicts > article")
    assert cards.count() == 3
    for i in range(3):
        text = cards.nth(i).inner_text()
        assert ("Passes" in text or "Fails" in text) and "Sharpe" in text and "vs buy-and-hold" in text, text
    assert page.inner_text("#headline").strip()
    assert page.locator(".section-error").count() == 0
    # Both charts: every series has a bar for every candle size (the SMA200 drawdowns were once missing).
    every_bar = {"Agent": 3, "Buy-and-hold": 3, "SMA200 rule": 3}
    assert _series_values(page, "sharpeBars") == every_bar and _series_values(page, "drawdownBars") == every_bar
    labels = page.evaluate("() => Chart.getChart(document.getElementById('sharpeBars')).data.labels")
    assert ["4-hour", "✓ passes"] in labels  # the passing size is marked in words
    # The agent card: a rating, a BTC share and a reason, never "Not enough data".
    assert page.locator("#nowPosition .chip").inner_text().strip() in (
        "Buy",
        "Overweight",
        "Hold",
        "Underweight",
        "Sell",
    )
    assert "in Bitcoin" in page.inner_text("#nowPosition") and page.inner_text("#nowWhy").startswith("Why: ")
    page.wait_for_function("() => document.getElementById('dataText').textContent.includes('live sync off')")
    assert page.get_attribute("#dataDot", "class") == "dot off"  # sync off is a setting, not a red error

    page.click("#tabbtn-trading")
    # The analyst chips are styled labels over hidden checkboxes: the selected team's ones come ticked.
    page.wait_for_selector('#tab-trading.active input[type="checkbox"]:checked', state="attached")

    assert page.errors == []


def test_a_section_that_cannot_render_says_so_and_the_rest_still_renders(page, server):
    # An overview without the verdict's headline (e.g. an older server): the verdict says it failed, with a retry;
    # the price and the agent's view still render.
    def without_headline(route):
        data = route.fetch().json()
        del data["evaluation"]["headline"]
        route.fulfill(json=data)

    page.route("**/api/overview", without_headline)
    _open_overview(page, server)
    verdict = page.locator("section:has(> #verdicts)")  # the message sits beside the cards' grid, not inside it
    assert "Couldn't load the verdict" in verdict.inner_text()
    assert verdict.locator("[data-retry]").count() == 1
    assert page.inner_text("#nowPrice").strip() and "trader now" in page.inner_text("#nowAgent")
    assert _chart_values(page, "priceHistory") > 1000
    assert any("could not render the verdict" in e for e in page.errors)  # logged, never swallowed


def test_a_server_older_than_its_files_asks_for_a_restart(page, server):
    def code_changed(route):
        route.fulfill(json={**route.fetch().json(), "code_changed": True})

    page.route("**/api/data/status", code_changed)
    _open_overview(page, server)
    page.wait_for_selector("#restartBanner:not([hidden])")
    assert page.get_attribute("#dataDot", "class") == "dot err"
    assert page.inner_text("#dataText") == "Restart the server"


def test_a_failed_sync_is_red_even_with_auto_sync_off(page, server):
    def failed(route):
        route.fulfill(json={**route.fetch().json(), "ok": False, "error": "Binance unreachable (test)"})

    page.route("**/api/data/status", failed)
    _open_overview(page, server)
    page.wait_for_function("() => document.getElementById('dataDot').className === 'dot err'")
    assert "Binance unreachable (test)" in page.text_content("#syncText")


def test_a_server_side_results_error_is_shown_in_the_section(page, server):
    def unreadable(route):
        data = route.fetch().json()
        data["evaluation"] = {"error": "OSError: metrics.csv unreadable"}
        route.fulfill(json=data)

    page.route("**/api/overview", unreadable)
    _open_overview(page, server)
    assert "metrics.csv unreadable" in page.inner_text("#overviewBody")
    with page.expect_request("**/api/overview/refresh"):  # retry is wired up wherever the message appears
        page.click("#overviewBody [data-retry] >> nth=0")


def test_an_old_figures_link_opens_the_overview(page, server):
    page.goto(f"{server}/#figures", wait_until="networkidle")
    page.wait_for_selector("#overviewBody:not([hidden])", timeout=60_000)
    assert page.locator(".tab").count() == 2
    assert page.get_attribute("#tabbtn-overview", "aria-selected") == "true"
    assert page.locator("#tab-overview.active").count() == 1 and not page.url.endswith("#figures")


def test_a_server_running_older_code_says_so_instead_of_an_empty_agent_card(page, server):
    # What the stale :8000 server sent: no "now", and a verdict without the fields this page renders.
    def old_payload(route):
        data = route.fetch().json()
        data.pop("now")
        data.pop("now_missing")
        data["evaluation"] = {k: data["evaluation"][k] for k in ("verdict", "forward", "passed_on", "test_curves_4h")}
        route.fulfill(json=data)

    page.route("**/api/overview", old_payload)
    _open_overview(page, server)
    assert "restart it" in page.inner_text("#nowWhy")
    assert "Couldn't load the verdict" in page.inner_text("#overviewBody")


def test_the_trading_tab_shows_real_prices_before_start_and_trades_after(page, server):
    page.goto(f"{server}/#trading", wait_until="networkidle")
    # Idle: the stored price as context, a real dollar axis, today's price, the starting wallet, Live disabled.
    page.wait_for_function(
        "() => (Chart.getChart(document.getElementById('liveChart'))?.data.datasets[4].data.length || 0) > 100"
    )
    ticks = page.evaluate(
        "() => Chart.getChart(document.getElementById('liveChart')).scales.y.ticks.map((t) => t.value)"
    )
    assert min(ticks) > 1000 and len(set(ticks)) > 2  # dollars, not the empty chart's "$0, $1, $1"
    stats = page.inner_text("#tradeStats")
    assert "$1,000.00" in stats
    price = page.locator(".stat", has_text="Bitcoin price").locator(".value").inner_text()
    assert price.startswith("$") and price not in ("–", "—")
    visible = page.eval_on_selector_all(
        "#priceLegend span", "els => els.filter((e) => !e.hidden).map((e) => e.textContent)"
    )
    assert visible == ["Before the session"]
    assert page.is_disabled("#modeLive") and "runs locally" in page.get_attribute('label[for="modeLive"]', "title")
    assert page.is_disabled("#stopBtn")

    # Start: candles arrive and the stats come alive.
    page.select_option("#period", "30d")
    page.evaluate("() => { document.getElementById('speed').value = 200; }")
    page.click("#startBtn")
    page.wait_for_function(
        "() => Chart.getChart(document.getElementById('liveChart')).data.datasets[0].data.length > 0"
    )
    page.wait_for_function("() => !document.getElementById('tradeStats').innerText.includes('—')")
    assert not page.is_disabled("#stopBtn") or page.inner_text("#statusPill") == "finished"
    assert page.errors == []
