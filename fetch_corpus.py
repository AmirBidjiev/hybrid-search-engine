"""Build a fresh EHP snapshot. The experiment uses the frozen, bundled version."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import json
import re
import time
import gzip
import html

ROOT = Path(__file__).resolve().parent
API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
CACHE = ROOT / ".cache" / "pages"


def clean(s):
    return " ".join(html.unescape(re.sub(r"</?[a-zA-Z][^<>]*>", " ", s)).split())


def year_records(year):
    query = ('JOURNAL:"Environ Health Perspect" AND HAS_ABSTRACT:y AND IN_PMC:y '
             f'AND FIRST_PDATE:[{year}-01-01 TO {year}-12-31]')
    cursor = "*"
    records = []
    while True:
        params = dict(query=query, resultType="core", format="json", pageSize=400,
                      cursorMark=cursor)
        path = CACHE / f"{year}-{len(records)}.json"
        if not path.exists():
            for attempt in range(5):
                try:
                    req = Request(API + "?" + urlencode(params), headers={"Accept-Encoding": "gzip"})
                    with urlopen(req, timeout=100) as response:
                        raw = response.read()
                        if response.headers.get("Content-Encoding") == "gzip":
                            raw = gzip.decompress(raw)
                    obj = json.loads(raw)
                    rows = obj["resultList"]["result"]
                    page = dict(count=obj["hitCount"], cursor=obj.get("nextCursorMark"),
                                rows=[{k: row.get(k) or "" for k in
                                       ("pmcid", "title", "abstractText", "doi", "firstPublicationDate")}
                                      for row in rows])
                    path.write_text(json.dumps(page), encoding="utf-8")
                    break
                except (OSError, ValueError, KeyError) as err:
                    print(year, attempt, str(err)[:100], flush=True)
                    if attempt == 4:
                        raise
                    time.sleep(2**attempt)
        page = json.loads(path.read_text(encoding="utf-8"))
        records.extend(page["rows"])
        if len(records) >= page["count"]:
            break
        if not page["cursor"] or page["cursor"] == cursor or not page["rows"]:
            raise RuntimeError(f"Incomplete results for {year}")
        cursor = page["cursor"]
    print(year, len(records), flush=True)
    return records


def collect():
    CACHE.mkdir(parents=True, exist_ok=True)
    by_id = {}
    seen = set()
    total = 0
    with ThreadPoolExecutor(max_workers=3) as executor:
        for rows in executor.map(year_records, range(2024, 1989, -1)):
            total += len(rows)
            for row in rows:
                pid = row["pmcid"]
                title = clean(row["title"])
                abstract = clean(row["abstractText"])
                if not pid or not title or len(abstract.split()) < 50 or abstract.casefold() in seen:
                    continue
                by_id[pid] = dict(id=pid, title=title, abstract=abstract, doi=row["doi"],
                                  date=row["firstPublicationDate"])
                seen.add(abstract.casefold())
    output = ROOT / "data" / "fresh.jsonl.gz"
    output.parent.mkdir(exist_ok=True)
    content = "".join(json.dumps(by_id[key], ensure_ascii=False) + "\n" for key in sorted(by_id))
    output.write_bytes(gzip.compress(content.encode(), mtime=0))
    print("Raw", total, "retained", len(by_id))


if __name__ == "__main__":
    collect()
