"""Fetch current Nikkei 225 constituents from the official Nikkei Indexes site."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup


SOURCE_URL = "https://indexes.nikkei.co.jp/en/nkave/index/component?idx=nk225"


def fetch_constituents() -> pd.DataFrame:
    response = requests.get(SOURCE_URL, timeout=30)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")
    update_text = None
    for text in soup.stripped_strings:
        if text.startswith("Update"):
            update_text = text.replace("Update:", "").replace("Update：", "").strip()
            break

    rows: list[dict[str, str]] = []
    for heading in soup.find_all("h3"):
        industry = heading.get_text(" ", strip=True)
        table = heading.find_next_sibling("table")
        if table is None:
            continue

        for tr in table.find_all("tr"):
            cells = [cell.get_text(" ", strip=True) for cell in tr.find_all(["td", "th"])]
            if len(cells) != 2 or cells[0] == "Code":
                continue

            code, company = cells
            rows.append(
                {
                    "ticker": f"{code}.T",
                    "code": code,
                    "company": company,
                    "industry": industry,
                    "index": "Nikkei 225",
                    "source_update": update_text or "",
                    "source_url": SOURCE_URL,
                    "retrieved_date": date.today().isoformat(),
                }
            )

    constituents = pd.DataFrame(rows).drop_duplicates(subset=["ticker"]).sort_values("ticker")
    if len(constituents) != 225:
        raise RuntimeError(f"Expected 225 Nikkei constituents, got {len(constituents)}")

    return constituents


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    data_dir = project_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    constituents = fetch_constituents()
    constituents.to_csv(data_dir / "nikkei225_constituents.csv", index=False)
    constituents[["ticker"]].to_csv(data_dir / "universe.csv", index=False)

    source_update = constituents["source_update"].iloc[0]
    print(f"Wrote {len(constituents)} Nikkei 225 constituents")
    print(f"Source update: {source_update}")
    print(f"Universe file: {data_dir / 'universe.csv'}")


if __name__ == "__main__":
    main()
