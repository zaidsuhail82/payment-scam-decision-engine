"""Capture the README screenshots from a running instance with headless Chrome.

Talks to Chrome over the DevTools protocol, so it needs nothing beyond a local Chrome or Chromium and
the ``websocket-client`` package. Usage:

    python scripts/screenshots.py --base http://localhost:8000 --out docs/screenshots
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import websocket


class Chrome:
    def __init__(self, binary: str, port: int = 9333) -> None:
        self.profile = tempfile.mkdtemp()
        self.proc = subprocess.Popen(
            [
                binary,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--hide-scrollbars",
                f"--remote-debugging-port={port}",
                f"--remote-allow-origins=http://127.0.0.1:{port}",
                f"--user-data-dir={self.profile}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(50):
            try:
                targets = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/json").read())
                page = next(t for t in targets if t["type"] == "page")
                break
            except Exception:
                time.sleep(0.2)
        self.ws = websocket.create_connection(page["webSocketDebuggerUrl"], max_size=None)
        self.seq = 0

    def call(self, method: str, **params):
        self.seq += 1
        self.ws.send(json.dumps({"id": self.seq, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.seq:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})

    def js(self, expression: str):
        return self.call("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)[
            "result"
        ].get("value")

    def wait_for(self, expression: str, timeout: float = 20.0) -> None:
        end = time.time() + timeout
        while time.time() < end:
            if self.js(expression):
                return
            time.sleep(0.25)
        raise TimeoutError(expression)

    def viewport(self, width: int, height: int, mobile: bool = False) -> None:
        self.call(
            "Emulation.setDeviceMetricsOverride",
            width=width,
            height=height,
            deviceScaleFactor=2 if mobile else 1,
            mobile=mobile,
        )

    def goto(self, url: str, ready: str) -> None:
        self.call("Page.navigate", url=url)
        self.wait_for("document.readyState === 'complete'")
        self.wait_for(ready)
        self.js("document.fonts.ready.then(() => true)")
        time.sleep(0.6)

    def shot(self, path: Path, full: bool = True, max_height: int = 4000) -> None:
        height = min(int(self.js("document.documentElement.scrollHeight")), max_height) if full else None
        width = int(self.js("window.innerWidth"))
        params = {"format": "png", "captureBeyondViewport": full}
        if full:
            params["clip"] = {"x": 0, "y": 0, "width": width, "height": height, "scale": 1}
        data = self.call("Page.captureScreenshot", **params)["data"]
        path.write_bytes(base64.b64decode(data))
        print("wrote", path)

    def close(self) -> None:
        self.ws.close()
        self.proc.terminate()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://localhost:8000")
    parser.add_argument("--out", default="docs/screenshots")
    parser.add_argument("--chrome", default="google-chrome")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    c = Chrome(args.chrome)
    try:
        c.call("Page.enable")
        c.viewport(1440, 1000)
        c.goto(f"{args.base}/", "document.querySelectorAll('table.ledger tbody tr').length > 0")
        c.shot(out / "queue.png", max_height=1500)
        first = c.js(
            "document.querySelector('table.ledger tbody tr') && (document.querySelector('table.ledger tbody tr').click(), true)"
        )
        if first:
            c.wait_for(
                "location.pathname.startsWith('/decisions/') && document.querySelector('.headline-amount') !== null"
            )
            time.sleep(1.2)
            c.shot(out / "decision.png", max_height=2400)
            decision_url = c.js("location.href")
        c.goto(f"{args.base}/score", "document.querySelectorAll('select#customer option').length > 0")
        c.js(
            "[...document.querySelectorAll('.tabs button')].find(b => b.textContent.includes('Safe account')).click()"
        )
        time.sleep(0.4)
        c.js(
            "[...document.querySelectorAll('button')].find(b => b.textContent.includes('Score payment')).click()"
        )
        c.wait_for("document.querySelector('.aside .stamp.big') !== null")
        time.sleep(0.6)
        c.shot(out / "score.png", max_height=1700)
        c.goto(f"{args.base}/policy", "document.querySelectorAll('table.ledger tbody tr').length >= 4")
        time.sleep(1.5)
        c.shot(out / "policy.png", max_height=2600)
        c.goto(f"{args.base}/models", "document.querySelectorAll('svg.chart').length >= 3")
        c.shot(out / "models.png", max_height=3600)
        c.goto(f"{args.base}/monitoring", "document.querySelectorAll('svg.chart').length >= 2")
        c.shot(out / "monitoring.png", max_height=3000)
        c.viewport(390, 844, mobile=True)
        if first:
            c.goto(decision_url, "document.querySelector('.headline-amount') !== null")
            time.sleep(1.0)
            c.shot(out / "mobile-decision.png", max_height=2600)
        c.goto(f"{args.base}/", "document.querySelectorAll('table.ledger tbody tr').length > 0")
        c.shot(out / "mobile-queue.png", full=False)
    finally:
        c.close()


if __name__ == "__main__":
    main()
