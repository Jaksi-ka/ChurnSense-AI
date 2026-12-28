from pathlib import Path
from playwright.sync_api import sync_playwright

BASE = Path(__file__).resolve().parents[1]
OUTPUT = BASE / "screenshots"

OUTPUT.mkdir(exist_ok=True)

URL = "http://localhost:8501"

pages = {
    "Business Overview": "business_overview.png",
    "Customer Analytics": "customer_analytics.png",
    "Model Performance": "model_performance.png",
    "Explainable AI": "explainable_ai.png"
}

with sync_playwright() as p:

    browser = p.chromium.launch(headless=True)

    page = browser.new_page(
        viewport={"width": 1920, "height": 1080},
        device_scale_factor=1
    )

    page.goto(URL, timeout=60000)

    page.get_by_text(
        "Business Overview", exact=True
    ).first.wait_for(timeout=60000)

    for section, filename in pages.items():

        page.get_by_test_id("stSidebar").get_by_text(
            section, exact=True
        ).click()

        page.wait_for_timeout(5000)

        page.screenshot(
            path=str(OUTPUT / filename),
            full_page=True
        )

        print(f"Captured: {filename}")

    browser.close()

print("Dashboard screenshots saved successfully!")