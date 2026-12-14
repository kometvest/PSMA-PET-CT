"""Minimal client for the public TCIA NBIA REST API (no login needed for public collections).

Endpoints used (NBIA v1): getSeries, getSOPInstanceUIDs, getSingleImage, getImage.
If TCIA retires v1 for your network, pass --api-base .../services/v2 together with
--guest-token (fetches an anonymous OAuth token) or use TCIA's own `tcia_utils` package.
"""
from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import requests

TOKEN_URL = "https://services.cancerimagingarchive.net/nbia-api/oauth/token"


class NBIAClient:
    def __init__(self, api_base: str, token: str | None = None, timeout: int = 120, retries: int = 4):
        self.base = api_base.rstrip("/")
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    @staticmethod
    def guest_token() -> str:
        r = requests.post(TOKEN_URL, data={"username": "nbia_guest", "password": "",
                                           "client_id": "NBIA", "grant_type": "password"}, timeout=60)
        r.raise_for_status()
        return r.json()["access_token"]

    def _get(self, endpoint: str, stream: bool = False, **params) -> requests.Response:
        url = f"{self.base}/{endpoint}"
        last = None
        for attempt in range(self.retries):
            try:
                r = self.session.get(url, params=params, timeout=self.timeout, stream=stream)
                if r.status_code == 200:
                    return r
                last = RuntimeError(f"HTTP {r.status_code} for {r.url}: {r.text[:200]}")
            except requests.RequestException as e:  # network hiccup -> retry
                last = e
            time.sleep(2 ** attempt)
        raise last

    # ---- metadata
    def get_series(self, collection: str, modality: str | None = None) -> list[dict]:
        params = {"Collection": collection, "format": "json"}
        if modality:
            params["Modality"] = modality
        r = self._get("getSeries", **params)
        return r.json() if r.content else []

    def get_sop_uids(self, series_uid: str) -> list[str]:
        r = self._get("getSOPInstanceUIDs", SeriesInstanceUID=series_uid, format="json")
        return [row["SOPInstanceUID"] for row in r.json()]

    # ---- pixels
    def get_single_image(self, series_uid: str, sop_uid: str) -> bytes:
        return self._get("getSingleImage", SeriesInstanceUID=series_uid, SOPInstanceUID=sop_uid).content

    def download_series(self, series_uid: str, dest: Path) -> Path:
        """Download one series as a zip and extract it into `dest` (skips if already populated)."""
        dest.mkdir(parents=True, exist_ok=True)
        if any(dest.iterdir()):
            return dest
        r = self._get("getImage", SeriesInstanceUID=series_uid)
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            z.extractall(dest)
        return dest
