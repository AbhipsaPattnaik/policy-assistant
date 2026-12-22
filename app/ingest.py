"""Step 1 of ingestion: read the PDFs and clean them. No chunking yet.

Run from the project root:  python -m app.ingest
Output: data/processed/<pdf name>.json  (cleaned text, one record per page)
"""
import json
import re
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

from app.config import DATA_DIR

PROCESSED_DIR = DATA_DIR / "processed"


def read_pages(path: Path) -> list[dict]:
    """Extract text from every PDF Page and Return one dict per page: {"pdf_page": int, "text": str}."""
    reader = PdfReader(str(path))
    return [
        {"pdf_page": i, "text": page.extract_text() or ""}
        for i, page in enumerate(reader.pages, start=1)
    ]


def remove_repeated_lines(pages: list[dict]) -> list[dict]:
    """Drop headers, footers and bare page numbers that repeat on many pages."""
    counts = Counter()
    for page in pages:
        for line in {ln.strip() for ln in page["text"].splitlines() if ln.strip()}:
            counts[line] += 1
    limit = max(3, int(len(pages) * 0.4))
    repeated = {line for line, n in counts.items() if n >= limit and len(line)<150}

    cleaned = []
    for page in pages:
        keep = [
            ln for ln in page["text"].splitlines()
            if ln.strip() not in repeated and not re.fullmatch(r"\s*\d{1,3}\s*", ln)
        ]
        cleaned.append({"pdf_page": page["pdf_page"], "text": "\n".join(keep)})
    return cleaned


def tidy(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_settings(pdf_path: Path) -> dict:
    """Optional settings file with the same name as the PDF, but .json."""
    settings_path = pdf_path.with_suffix(".json")
    if settings_path.exists():
        return json.loads(settings_path.read_text(encoding="utf-8"))
    return {}


def policy_for(printed_page: int, policies: list[dict]) -> str:
    for p in policies:
        if p["start"] <= printed_page <= p["end"]:
            return p["name"]
    return "General"


def preprocess_pdf(path: Path) -> list[dict]:
    settings = load_settings(path)
    title = settings.get("title") or path.stem.replace("_", " ").title()
    offset = settings.get("page_offset", 0)          # pdf page = printed page + offset
    skip = set(settings.get("skip_pdf_pages", []))
    policies = settings.get("policies", [])

    records = []
    for page in remove_repeated_lines(read_pages(path)):
        pdf_page = page["pdf_page"]
        if pdf_page in skip:
            continue
        text = tidy(page["text"])

        printed = pdf_page - offset
        records.append(
            {
                "title": title,
                "source": path.name,
                "policy": policy_for(printed, policies),
                "page": printed,
                "pdf_page": pdf_page,
                "text": text,
            }
        )
    print(f"\n[DEBUG] Preprocessing Done")
    return records


def run():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(DATA_DIR.glob("**/*.pdf"))

    if not pdfs:
        raise SystemExit(f"No PDFs found in {DATA_DIR}")

    all_records = []

    for pdf in pdfs:
        records = preprocess_pdf(pdf)

        out = PROCESSED_DIR / f"{pdf.stem}.json"

        out.write_text(
            json.dumps(records, indent=2, ensure_ascii=False),
            encoding="utf-8"
        )

        all_records.extend(records)

        print(f"\n{pdf.name}: {len(records)} pages kept -> {out.name}")

        per_policy = Counter(r["policy"] for r in records)

        for policy, n in per_policy.items():
            chars = sum(
                len(r["text"])
                for r in records
                if r["policy"] == policy
            )
            print(f"   {policy}: {n} pages, {chars} characters")

    return all_records