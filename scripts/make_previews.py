"""Screenshots and GIF of the UI. Uses the test stand-in models (no downloads).
Needs: pip install playwright pillow && playwright install chromium"""
import tempfile
import threading
import time

import uvicorn
from PIL import Image
from playwright.sync_api import sync_playwright

from app.config import Settings
from app.generator import Extractive
from app.main import create_app
from tests.conftest import SAMPLE, FakeEmbeddings, FakeReranker

app = create_app(Settings(_env_file=None, storage_dir=tempfile.mkdtemp()),
                 FakeEmbeddings(), FakeReranker(), Extractive())
server = uvicorn.Server(uvicorn.Config(app, port=8765, log_level="error"))
threading.Thread(target=server.run, daemon=True).start()
while not server.started:
    time.sleep(0.1)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 900, "height": 760}, color_scheme="light")
    page.goto("http://127.0.0.1:8765")
    page.screenshot(path="docs/screenshots/01_home.png")
    page.set_input_files("#file", str(SAMPLE))
    page.click("#up")
    page.wait_for_selector("text=Indexed:")
    page.screenshot(path="docs/screenshots/02_uploaded.png")
    page.fill("#q", "What is the daily meal limit during business travel?")
    page.click("#ask")
    page.wait_for_selector("summary")
    page.click("summary >> nth=0")
    page.screenshot(path="docs/screenshots/03_answer.png")
    page.fill("#q", "Who painted the Mona Lisa?")
    page.click("#ask")
    page.wait_for_selector("text=I could not find")
    page.screenshot(path="docs/screenshots/04_refusal.png")
    browser.close()
server.should_exit = True

frames = [Image.open(f"docs/screenshots/{n}.png").convert("RGB")
          for n in ["01_home", "02_uploaded", "03_answer", "04_refusal"]]
frames[0].save("docs/demo.gif", save_all=True, append_images=frames[1:], duration=2000, loop=0)
