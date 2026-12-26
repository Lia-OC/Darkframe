"""Static guard: Darkframe must not contain networking code.

The whole point of the project is a local-only editor (no login, no upload, no
telemetry).  These tests fail if someone adds network imports to the package.
"""
from __future__ import annotations

import ast
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, "darkframe")

FORBIDDEN_MODULES = {
    "socket", "ssl", "urllib", "urllib2", "urllib3", "http", "httpx", "requests",
    "ftplib", "smtplib", "poplib", "imaplib", "telnetlib", "xmlrpc", "webbrowser",
    "asyncio", "aiohttp", "websocket", "websockets", "paramiko", "pycurl",
}
FORBIDDEN_NAMES = {"QNetworkAccessManager", "QNetworkRequest", "QNetworkReply",
                   "QWebEngineView", "QWebEnginePage", "QDesktopServices"}


def iter_sources():
    for dirpath, _dirs, files in os.walk(PKG):
        for f in files:
            if f.endswith(".py"):
                yield os.path.join(dirpath, f)
    # Also guard the top-level launcher/support scripts shipped with the app.
    for extra in ("launcher.py",):
        p = os.path.join(ROOT, extra)
        if os.path.isfile(p):
            yield p


def test_no_network_imports():
    offenders = []
    for path in iter_sources():
        tree = ast.parse(open(path, encoding="utf-8").read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in FORBIDDEN_MODULES or alias.name.startswith("PySide6.QtNetwork"):
                        offenders.append((path, alias.name))
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".")[0]
                if root in FORBIDDEN_MODULES or mod.startswith("PySide6.QtNetwork"):
                    offenders.append((path, mod))
                if root == "PySide6":
                    for alias in node.names:
                        if alias.name == "QtNetwork":
                            offenders.append((path, "PySide6.QtNetwork"))
            elif isinstance(node, ast.Call):
                # Dynamic imports of network modules are not allowed either.
                fn = node.func
                if isinstance(fn, ast.Attribute) and fn.attr == "import_module":
                    for a in node.args:
                        if isinstance(a, ast.Constant) and isinstance(a.value, str):
                            if a.value.split(".")[0] in FORBIDDEN_MODULES:
                                offenders.append((path, f"import_module({a.value})"))
    assert not offenders, f"network imports found: {offenders}"


def test_no_network_qt_classes():
    offenders = []
    for path in iter_sources():
        src = open(path, encoding="utf-8").read()
        for name in FORBIDDEN_NAMES:
            if name in src:
                offenders.append((path, name))
        if "QtNetwork" in src:
            offenders.append((path, "QtNetwork"))
    assert not offenders, f"network-capable Qt classes referenced: {offenders}"


def test_no_urls_in_package():
    import re
    from urllib.parse import urlsplit
    allowed_hosts = {"www.w3.org", "ns.nikon.com", "ns.adobe.com", "purl.org", "darkframe.local"}
    offenders = []
    for path in iter_sources():
        src = open(path, encoding="utf-8").read()
        for m in re.finditer(r"https?://[^\s\"'<>]+", src):
            url = m.group()
            try:
                host = (urlsplit(url).hostname or "").lower()
            except Exception:
                host = ""
            if host in allowed_hosts:
                continue
            offenders.append((path, url))
    assert not offenders, f"unexpected URLs in package: {offenders}"
