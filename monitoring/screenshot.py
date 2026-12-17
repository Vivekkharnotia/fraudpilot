"""Screenshot the Grafana dashboard (run by the Monitoring stack workflow)."""
import asyncio

from playwright.async_api import async_playwright


async def main() -> None:
    async with async_playwright() as p:
        b = await p.chromium.launch(args=["--disable-dev-shm-usage"])
        pg = await b.new_page(viewport={"width": 1600, "height": 1000})
        pg.on("console", lambda m: m.type == "error" and print("console error:", m.text[:300]))
        pg.on("requestfailed", lambda r: print("request failed:", r.url[:150], r.failure))
        url = "http://localhost:3000/d/fraudpilot/fraudpilot?orgId=1&from=now-6m&to=now&kiosk"
        for attempt in range(4):   # Grafana's front end can take a while to load on a cold start
            await pg.goto(url, wait_until="networkidle", timeout=120000)
            try:
                # Wait until the last panel's title is on screen (works across Grafana versions).
                await pg.get_by_text("Drift and recall over time").first.wait_for(timeout=60000)
                break
            except Exception:
                print(f"attempt {attempt + 1}: panels not rendered yet")
                await pg.wait_for_timeout(5000)
        else:
            raise SystemExit("Grafana dashboard did not render")
        await pg.wait_for_timeout(6000)   # let the panels draw their data
        await pg.screenshot(path="docs/grafana.png")
        await b.close()

asyncio.run(main())
