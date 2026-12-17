"""Screenshot the Grafana dashboard (run by the Monitoring stack workflow)."""
import asyncio

from playwright.async_api import async_playwright


async def main() -> None:
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={"width": 1600, "height": 1000})
        await pg.goto("http://localhost:3000/d/fraudpilot/fraudpilot?orgId=1&from=now-6m&to=now&kiosk")
        await pg.wait_for_timeout(9000)
        await pg.screenshot(path="docs/grafana.png")
        await b.close()

asyncio.run(main())
