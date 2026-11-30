"""The dashboard in a real browser (headless Chromium): both tabs render, with no console errors.

The API tests check the data; these check that the page turns it into content. A page that throws while
rendering can still receive every API answer with a 200, so only a browser catches it.

Runs where Playwright and its Chromium are installed (CI's browser job):
    pip install playwright && python -m playwright install chromium
    python -m pytest -m browser

Locally a missing Chromium or snapshot skips these tests. CI sets BROWSER_TESTS_REQUIRED=1, which turns every such
skip into a failure, so a green browser job always means the tests ran.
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

REQUIRED = os.environ.get("BROWSER_TESTS_REQUIRED") == "1"


def _unavailable(reason: str):
    """Skip locally; fail where the browser tests are required (CI)."""
    if REQUIRED:
        pytest.fail(f"browser tests required but cannot run: {reason}", pytrace=False)
    pytest.skip(reason, allow_module_level=True)


try:
    import playwright.sync_api as playwright_api
except ImportError:
    _unavailable("Playwright is not installed")
if not any(config.RAW_DIR.glob("*.parquet")):
    _unavailable("no raw snapshot")

ROOT = Path(__file__).resolve().parents[1]
READY_TIMEOUT = 240  # seconds: the first overview replays the agents on every candle size

pytestmark = [
    pytest.mark.browser,
    pytest.mark.timeout(READY_TIMEOUT + 60),  # the first test also waits for the server's first overview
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
            _unavailable(f"Chromium is not installed for Playwright: {exc.message.splitlines()[0]}")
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
    page.goto(f"{base}/#overview", wait_until="networkidle")  # the page opens on the Process tab
    page.wait_for_selector("#overviewBody:not([hidden])", timeout=60_000)


def _wait_for_multi_agent(page) -> None:
    """The multi-agent sections render on their tab once the server's replays are built."""
    page.wait_for_selector("#multiBody:not([hidden])", state="attached", timeout=60_000)


WALLET_POINTS = """() => { const d = Chart.getChart(document.getElementById('finalWallet'))?.data.datasets[0];
    return d ? (d._data || d.data).length : 0; }"""  # _data: the full series behind Chart.js's decimated sample


def _wallet_points(page) -> int:
    return page.evaluate(WALLET_POINTS)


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
    # The Overview is the final pick (docs/15): its verdict, its headline numbers, and its full test-window replay
    # drawn at the end state, with every position change and its reason. An empty section once passed this test.
    assert "Passes" in page.inner_text("#finalHeadline") and "Inkling-2-Mini" in page.inner_text("#finalLead")
    assert "not significant (DSR 0.81" in page.inner_text("#finalLead")  # docs/15 §10.2, next to p = 0.03
    stats = page.inner_text("#finalStats")
    assert "+82.1%" in stats and "+1.52" in stats and "13" in stats, stats
    assert page.locator("#finalTable tbody tr").count() == 3
    page.wait_for_function("() => document.getElementById('fpCount').textContent === '13 of 13'")
    assert _wallet_points(page) > 10_000 and page.locator("#fpReasons li").count() == 13
    assert page.inner_text("#fpNow").startswith("29 Sep 2026")
    assert page.locator("#tab-overview #verdicts, #tab-overview #nowPosition").count() == 0  # one agent per place
    # The earlier multi-agent approach, on its own tab: one verdict card per candle size.
    _wait_for_multi_agent(page)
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
    _wait_for_multi_agent(page)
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


def test_an_old_figures_link_opens_the_process_tab(page, server):
    page.goto(f"{server}/#figures", wait_until="networkidle")
    page.wait_for_selector("#tab-process.active .p-step", timeout=60_000)
    assert page.locator(".tab").count() == 3
    assert page.get_attribute("#tabbtn-process", "aria-selected") == "true"
    assert page.locator("#tab-process.active").count() == 1 and not page.url.endswith("#figures")


def test_the_process_tab_shows_every_step_with_its_figures(page, server):
    page.goto(f"{server}/", wait_until="networkidle")
    assert page.locator("#tab-process.active").count() == 1  # the page opens on the project's story
    assert page.locator("#processRail a").count() == page.locator(".p-step").count() == 8
    broken = page.evaluate("[...document.querySelectorAll('.p-fig img')]"
                           ".filter((i) => { i.loading = 'eager'; return !i.complete || !i.naturalWidth; }).length")
    page.wait_for_function("[...document.querySelectorAll('.p-fig img')].every((i) => i.complete)", timeout=30_000)
    assert page.locator(".p-fig.missing").count() == 0, broken
    page.click("#tab-process [data-goto=overview]")
    assert page.locator("#tab-overview.active").count() == 1 and page.url.endswith("#overview")
    assert not page.errors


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
    _wait_for_multi_agent(page)
    assert "restart it" in page.inner_text("#nowWhy")
    assert "Couldn't load the verdict" in page.inner_text("#tab-trading")
    # No final pick in an old server's payload: the section says so instead of staying blank.
    assert "Couldn't load the final pick" in page.inner_text("#overviewBody")


def test_the_final_pick_replays_hour_by_hour_and_jumps_to_the_end(page, server):
    _open_overview(page, server)
    page.wait_for_function("() => document.getElementById('fpCount').textContent === '13 of 13'")
    full = _wallet_points(page)
    page.select_option("#fpSpeed", "720")
    page.click("#fpPlay")  # from the end: replays from the first hour
    page.wait_for_function(f"() => {{ const n = ({WALLET_POINTS})(); return n > 50 && n < {full}; }}")
    assert page.inner_text("#fpPlay") == "⏸ Pause"
    page.wait_for_function("() => document.querySelectorAll('#fpReasons li').length >= 1")
    page.click("#fpEnd")
    assert _wallet_points(page) == full and page.inner_text("#fpCount") == "13 of 13"
    assert page.inner_text("#fpPlay") == "▶ Replay from the start" and page.is_disabled("#fpEnd")
    assert page.errors == []


def test_a_missing_replay_says_so_in_its_section(page, server):
    page.route("**/api/final-pick/replay", lambda route: route.fulfill(status=404, body="no decisions"))
    _open_overview(page, server)
    page.wait_for_selector("#fpNow .section-error")
    assert "Couldn't load the replay" in page.inner_text("#fpNow")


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


def test_an_amber_dot_says_in_plain_words_which_input_is_behind(page, server):
    def synced(route):
        route.fulfill(json={**route.fetch().json(), "ok": True, "auto_sync": True, "code_changed": False})

    def stale_news(route):
        data = route.fetch().json()
        if data.get("status") == "ready":
            data["freshness"] = [
                {"name": "Prices", "last": data["data"]["last"], "state": "ok", "note": "Last closed hourly candle."},
                {"name": "News (4h agent)", "last": "2026-11-26", "state": "stale", "note": "Stale since 26 Nov 2026."},
            ]
        route.fulfill(json=data)

    page.route("**/api/data/status", synced)
    page.route("**/api/overview", stale_news)
    _open_overview(page, server)
    page.wait_for_function("() => document.getElementById('dataDot').className === 'dot stale'")
    title = page.get_attribute("#dataPill", "title")
    assert "News (4h agent) is behind" in title and "Prices are up to date" in title, title
