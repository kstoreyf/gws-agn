#!/usr/bin/env python
"""Compare the cited entries of refs.bib with their INSPIRE records (the reference-list gate).

    python scripts/check_references.py [--all] [--cache DIR] [--out report.md]

For every key cited in main.tex (or every entry of refs.bib with --all) it fetches the INSPIRE record
(by arXiv number, else by DOI, else by texkey) and compares journal, volume, first page or article
number, year, DOI, first author and title. It prints one line per difference and lists the entries
that refs.bib holds as preprints while INSPIRE gives a journal. It edits nothing.

Requests carry an arXiv number, a DOI or a texkey and nothing else. Records are cached as JSON
(default: a directory `refcheck_cache` beside the report, or --cache), so a second run is offline.
"""
import argparse
import json
import os
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)
FIELDS = ("titles.title,authors.full_name,collaborations.value,publication_info,dois.value,"
          "arxiv_eprints.value,texkeys,document_type,imprints.date,preprint_date")
API = "https://inspirehep.net/api"


def cited_keys(tex):
    body = "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.split("\n"))
    keys = set()
    for m in re.finditer(r"\\cite[a-zA-Z]*\*?(?:\[[^\]]*\])*\{([^}]*)\}", body, flags=re.S):
        keys.update(k.strip() for k in m.group(1).split(",") if k.strip())
    return keys


def parse_bib(text):
    """Entries of the INSPIRE-style file: key -> dict of fields (values without the outer quotes or braces)."""
    out = {}
    for m in re.finditer(r"^@(\w+)\{([^,]+),(.*?)^\}", text, flags=re.M | re.S):
        kind, key, body = m.group(1).lower(), m.group(2).strip(), m.group(3)
        d = {"_type": kind}
        for f in re.finditer(r'^\s*(\w+)\s*=\s*(?:"(.*?)"|\{(.*?)\}|(\d+))\s*,?\s*$', body, flags=re.M | re.S):
            d[f.group(1).lower()] = (f.group(2) or f.group(3) or f.group(4) or "").strip()
        out[key] = d
    return out


def norm(s):
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"\\[a-zA-Z]+\s*|\$[^$]*\$|[{}\\'\"`^~.,:;\-\u2013\u2014_]", " ", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def journal_norm(s):
    return re.sub(r"[^a-z]", "", norm(s))


def fetch(entry, key, cache, pause):
    path = os.path.join(cache, re.sub(r"[^A-Za-z0-9]", "_", key) + ".json")
    if os.path.exists(path):
        return json.load(open(path))
    if entry.get("eprint"):
        url = f"{API}/arxiv/{urllib.parse.quote(entry['eprint'])}?fields={FIELDS}"
    elif entry.get("doi"):
        url = f"{API}/doi/{urllib.parse.quote(entry['doi'].replace(chr(92), ''), safe='/')}?fields={FIELDS}"
    else:
        q = urllib.parse.quote(f'texkey:"{key}"')
        url = f"{API}/literature?q={q}&size=1&fields={FIELDS}"
    req = urllib.request.Request(url, headers={"User-Agent": "reference-check/1.0", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=40) as r:
            data = json.load(r)
    except Exception as e:  # noqa: BLE001
        data = {"_error": f"{type(e).__name__}: {e}", "_url": url}
    if "hits" in data:
        hits = data["hits"]["hits"]
        data = hits[0] if hits else {"_error": "no record for the texkey", "_url": url}
    if "_error" not in data:
        json.dump(data, open(path, "w"))
    time.sleep(pause)
    return data


def compare(key, e, rec):
    """List of (severity, text). Severity: 'DIFF' needs a look, 'NOTE' is information."""
    if "_error" in rec:
        return [("NOREC", rec["_error"])]
    md = rec.get("metadata", {})
    out = []
    pubs = [p for p in md.get("publication_info", []) if p.get("journal_title")]
    # the bib entry's journal against any of the record's publications (erratum entries come second)
    if e.get("journal"):
        if not pubs:
            out.append(("DIFF", f"bib has {e['journal']} {e.get('volume', '')}, INSPIRE has no journal"))
        else:
            want = journal_norm(e["journal"])
            same = [p for p in pubs if journal_norm(p["journal_title"]) == want] or pubs[:1]
            p = same[0]
            got_j = p.get("journal_title", "")
            if journal_norm(got_j) != want:
                out.append(("DIFF", f"journal: bib '{e['journal']}', INSPIRE '{got_j}'"))
            vol = str(p.get("journal_volume", ""))
            if e.get("volume") and vol and e["volume"].strip() != vol:
                out.append(("DIFF", f"volume: bib {e['volume']}, INSPIRE {vol}"))
            page = str(p.get("artid") or p.get("page_start") or "")
            bibpage = re.split(r"[-\u2013]+", e.get("pages", ""))[0].strip()
            if bibpage and page and bibpage.lstrip("0") != page.lstrip("0"):
                alt = str(p.get("page_start") or "")
                if bibpage.lstrip("0") != alt.lstrip("0"):
                    out.append(("DIFF", f"pages: bib {e.get('pages')}, INSPIRE {page}"))
            if not bibpage and page:
                out.append(("NOTE", f"bib has no page; INSPIRE {page}"))
            yr = str(p.get("year", ""))
            if e.get("year") and yr and e["year"] != yr:
                out.append(("DIFF", f"year: bib {e['year']}, INSPIRE (journal) {yr}"))
    elif pubs:
        p = pubs[0]
        out.append(("PUBLISHED", f"bib is a preprint; INSPIRE: {p.get('journal_title')} {p.get('journal_volume', '')}, "
                    f"{p.get('artid') or p.get('page_start', '')} ({p.get('year', '')})"))
    dois = [d["value"].lower() for d in md.get("dois", [])]
    bibdoi = e.get("doi", "").replace("\\", "").lower()
    if bibdoi and dois and bibdoi not in dois:
        out.append(("DIFF", f"doi: bib {bibdoi}, INSPIRE {dois[0]}"))
    if not bibdoi and dois and e.get("journal"):
        out.append(("NOTE", f"bib has no doi; INSPIRE {dois[0]}"))
    eps = [a["value"] for a in md.get("arxiv_eprints", [])]
    if e.get("eprint") and eps and e["eprint"] not in eps:
        out.append(("DIFF", f"eprint: bib {e['eprint']}, INSPIRE {eps[0]}"))
    if not e.get("eprint") and eps:
        out.append(("NOTE", f"bib has no eprint; INSPIRE {eps[0]}"))
    # first author (family name) and title
    authors = md.get("authors", [])
    if authors and e.get("author"):
        fam_rec = norm(authors[0]["full_name"].split(",")[0])
        fam_bib = norm(re.split(r"\s+and\s+", e["author"])[0].split(",")[0])
        if fam_rec != fam_bib and fam_rec not in fam_bib and fam_bib not in fam_rec:
            out.append(("DIFF", f"first author: bib '{fam_bib}', INSPIRE '{fam_rec}'"))
        nbib = len(re.split(r"\s+and\s+", e["author"]))
        if "others" not in e["author"] and nbib != len(authors) and not e.get("collaboration"):
            out.append(("DIFF", f"number of authors: bib {nbib}, INSPIRE {len(authors)}"))
    titles = [norm(t["title"]) for t in md.get("titles", [])]
    if e.get("title") and titles:
        tb = norm(e["title"])
        if not any(tb == t or tb[:40] == t[:40] for t in titles):
            out.append(("DIFF", f"title: bib '{e['title'][:70]}', INSPIRE '{md['titles'][0]['title'][:70]}'"))
    keys = md.get("texkeys", [])
    if keys and key not in keys:
        out.append(("NOTE", f"texkey not among INSPIRE's {keys}"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--all", action="store_true", help="every entry of refs.bib, not only the cited ones")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--out", default=None, help="write the report here too")
    ap.add_argument("--pause", type=float, default=0.6, help="seconds between requests")
    a = ap.parse_args(argv)
    bib = parse_bib(open(os.path.join(PAPER, "refs.bib")).read())
    keys = sorted(bib) if a.all else sorted(cited_keys(open(os.path.join(PAPER, "main.tex")).read()))
    cache = a.cache or os.path.join(os.path.dirname(os.path.abspath(a.out)) if a.out else os.getcwd(), "refcheck_cache")
    os.makedirs(cache, exist_ok=True)
    lines, count = [], {}
    for k in keys:
        if k not in bib:
            lines.append(f"MISSING  {k}: cited, not in refs.bib")
            continue
        res = compare(k, bib[k], fetch(bib[k], k, cache, a.pause))
        for sev, txt in res:
            count[sev] = count.get(sev, 0) + 1
            lines.append(f"{sev:9s}{k}: {txt}")
        if not res:
            count["OK"] = count.get("OK", 0) + 1
    head = f"{len(keys)} entries checked against INSPIRE: " + ", ".join(f"{v} {s}" for s, v in sorted(count.items()))
    text = "\n".join([head] + lines)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
