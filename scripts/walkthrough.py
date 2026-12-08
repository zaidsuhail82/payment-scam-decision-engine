"""Record a short captioned walkthrough of the running app as an animated GIF for the README.

Needs Chrome, the ``websocket-client`` and ``Pillow`` packages, and the app running with demo data:

    python scripts/walkthrough.py --chrome google-chrome --base http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import io
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from screenshots import Chrome

W, H, OUT_W = 1440, 900, 960
FONT = Path(__file__).resolve().parents[1] / "web/node_modules/@fontsource/ibm-plex-sans/files/ibm-plex-sans-latin-500-normal.woff"


def caption_font(size: int):
    try:
        return ImageFont.truetype(str(FONT), size)
    except OSError:
        return ImageFont.load_default()


class Recorder:
    def __init__(self, chrome: Chrome) -> None:
        self.c = chrome
        self.frames: list[tuple[Image.Image, int]] = []
        self.caption = ""
        self.font = caption_font(22)

    def grab(self, ms: int) -> None:
        import base64

        data = self.c.call("Page.captureScreenshot", format="png")["data"]
        img = Image.open(io.BytesIO(base64.b64decode(data))).convert("RGB").resize((W, H))
        if self.caption:
            bar = Image.new("RGB", (W, 64), (21, 24, 28))
            d = ImageDraw.Draw(bar)
            d.text((32, 18), self.caption, font=self.font, fill=(243, 240, 232))
            img.paste(bar, (0, H - 64))
        self.frames.append((img.resize((OUT_W, int(H * OUT_W / W)), Image.LANCZOS), ms))

    def hold(self, caption: str, ms: int) -> None:
        self.caption = caption
        self.grab(ms)

    def save(self, path: Path) -> None:
        images = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f, _ in self.frames]
        images[0].save(path, save_all=True, append_images=images[1:], duration=[ms for _, ms in self.frames], loop=0, optimize=True)
        print("wrote", path, f"{path.stat().st_size // 1024} KB", len(images), "frames")


def click(c: Chrome, selector_js: str) -> None:
    c.js(f"(() => {{ const el = {selector_js}; el.click(); return true; }})()")


def show_phone(c: Chrome) -> None:
    c.js("(() => { const p = document.querySelector('.phone'); if (p) window.scrollTo(0, p.getBoundingClientRect().top + window.scrollY - 70); return true; })()")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome", default="google-chrome")
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="docs/walkthrough.gif")
    args = ap.parse_args()

    c = Chrome(args.chrome)
    c.viewport(W, H)
    r = Recorder(c)
    try:
        c.goto(args.base + "/", "!!(document.querySelectorAll('tbody tr').length > 0)")
        r.hold("1  The review queue: payments the policy held or warned on, highest cost first", 3200)
        click(c, "document.querySelector('tr.link')")
        c.wait_for("!!(location.pathname.startsWith('/decisions/') && document.querySelector('.page-head'))")
        time.sleep(1.2)
        r.hold("2  One held payment: scam probability, reasons in plain English and the cost of each action", 3600)
        c.js("window.scrollBy({top: 520, behavior: 'instant'})")
        time.sleep(0.6)
        r.hold("2  One held payment: scam probability, reasons in plain English and the cost of each action", 2800)

        c.goto(args.base + "/customer", "!!(document.querySelector('.story'))")
        show_phone(c)
        r.hold("3  Customer view: the same check, seen from a made-up bank's app", 2600)
        click(c, "[...document.querySelectorAll('.story')].find(b => b.textContent.includes('caller'))")
        time.sleep(0.6)
        show_phone(c)
        r.hold("3  A caller says the account is at risk and asks for a transfer to a 'safe account'", 2600)
        click(c, "document.querySelector('.app-send')")
        time.sleep(0.25)
        show_phone(c)
        r.hold("3  The bank's payment system asks Interdict before the money leaves", 900)
        c.wait_for("!!(!document.querySelector('.app-spinner'))")
        time.sleep(0.5)
        show_phone(c)
        r.hold("3  Interdict holds it: the customer is told to wait for a call, the fraud team sees why", 4200)
        click(c, "[...document.querySelectorAll('.story')].find(b => b.textContent.includes('someone you know'))")
        time.sleep(0.8)
        click(c, "document.querySelector('.app-send')")
        c.wait_for("!!(!document.querySelector('.app-spinner') && document.querySelector('.app-badge, .app-warn'))")
        time.sleep(0.5)
        show_phone(c)
        r.hold("3  A routine payment to a saved payee goes straight through", 3200)

        c.goto(args.base + "/policy", "!!(document.querySelector('table'))")
        time.sleep(0.8)
        r.hold("4  The decision policy: change the costs or the analyst capacity and replay the test period", 3400)
        c.goto(args.base + "/models", "!!(document.querySelector('svg'))")
        time.sleep(0.8)
        r.hold("5  Models: LightGBM against logistic regression and the rules baseline", 3000)
    finally:
        c.close()
    r.save(Path(args.out))


if __name__ == "__main__":
    main()
