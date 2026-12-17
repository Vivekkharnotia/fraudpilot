"""Screenshot the Grafana dashboard (run by the Monitoring stack workflow)."""
import asyncio

from playwright.async_api import async_playwright


async def main() -> None:
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1600, "height": 1000})
        url = "http://localhost:3000/d/fraudpilot/fraudpilot?orgId=1&from=now-6m&to=now&kiosk"
        for attempt in range(4):   # Grafana's front end can take a while to load on a cold start
            await pg.goto(url, wait_until="networkidle", timeout=120000)
            try:
                await pg.wait_for_function("document.querySelectorAll('.react-grid-item').length >= 8", timeout=60000)
                break
            except Exception:
                await pg.wait_for_timeout(5000)
        await pg.wait_for_timeout(6000)   # let the panels draw their data
        await pg.screenshot(path="docs/grafana.png")
        await b.close()

asyncio.run(main())
