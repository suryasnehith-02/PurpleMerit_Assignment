import argparse
from collections import deque
import hashlib
from html.parser import HTMLParser
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Dict, List, Set, Tuple


USER_AGENT = "Mozilla/5.0 (compatible; CatalogCollector/1.0)"
CATALOG_HINTS = (
    "catalog",
    "course",
    "courses",
    "program",
    "bulletin",
    "curriculum",
    "undergraduate",
    "graduate",
)


class LinkExtractor(HTMLParser):
    """Extract all anchor href links from HTML content."""

    def __init__(self) -> None:
        super().__init__()
        self.links: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, str]]) -> None:
        if tag.lower() != "a":
            return
        for key, value in attrs:
            if key.lower() == "href" and value:
                self.links.append(value)


def is_http_url(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    return parsed.scheme in {"http", "https"}


def load_sources(sources_file: str) -> List[str]:
    path = Path(sources_file)
    if not path.exists():
        raise FileNotFoundError(f"Sources file not found: {path.resolve()}")

    sources: List[str] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        sources.append(line)
    if not sources:
        raise ValueError("No URLs found in sources file.")
    return sources


def safe_slug(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = value.strip("-")
    return value or "catalog"


def infer_extension(url: str, content_type: str) -> str:
    ct = (content_type or "").lower()
    if "application/pdf" in ct:
        return ".pdf"
    if "text/html" in ct:
        return ".html"

    parsed = urllib.parse.urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    if suffix in {".pdf", ".html", ".htm"}:
        return ".html" if suffix == ".htm" else suffix
    return ".html"


def build_filename(url: str, extension: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = safe_slug(parsed.netloc)
    tail = Path(parsed.path).stem or "index"
    tail = safe_slug(tail)
    digest = hashlib.md5(url.encode("utf-8")).hexdigest()[:8]
    return f"{host}_{tail}_{digest}{extension}"


def download_url(url: str, timeout: int = 20) -> Tuple[bytes, Dict[str, str]]:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as resp:
        content = resp.read()
        headers = {
            "content_type": resp.headers.get("Content-Type", ""),
            "status": str(resp.status),
        }
        return content, headers


def normalize_link(base_url: str, href: str) -> str:
    joined = urllib.parse.urljoin(base_url, href.strip())
    parsed = urllib.parse.urlparse(joined)
    cleaned = parsed._replace(fragment="", query=parsed.query)
    return cleaned.geturl()


def is_internal_link(candidate_url: str, root_url: str) -> bool:
    c = urllib.parse.urlparse(candidate_url)
    r = urllib.parse.urlparse(root_url)
    return c.netloc == r.netloc


def looks_like_catalog_url(url: str) -> bool:
    lower = url.lower()
    return any(hint in lower for hint in CATALOG_HINTS) or lower.endswith(".pdf")


def extract_html_links(html_bytes: bytes, base_url: str) -> List[str]:
    try:
        html_text = html_bytes.decode("utf-8", errors="ignore")
    except Exception:
        return []
    parser = LinkExtractor()
    parser.feed(html_text)
    normalized = []
    for href in parser.links:
        url = normalize_link(base_url, href)
        if is_http_url(url):
            normalized.append(url)
    return normalized


def crawl_catalog_links(
    root_url: str,
    timeout: int = 20,
    max_depth: int = 1,
    max_pages: int = 40,
) -> List[str]:
    """
    Crawl internal links from a root catalog page.
    Returns catalog-like internal URLs (HTML/PDF).
    """
    discovered: Set[str] = set()
    visited: Set[str] = set()
    queue = deque([(root_url, 0)])

    while queue and len(visited) < max_pages:
        current, depth = queue.popleft()
        if current in visited:
            continue
        visited.add(current)

        try:
            content, headers = download_url(current, timeout=timeout)
        except (urllib.error.URLError, TimeoutError, ValueError):
            continue

        content_type = (headers.get("content_type", "") or "").lower()
        ext = infer_extension(current, content_type)
        if looks_like_catalog_url(current) and ext in {".pdf", ".html"}:
            discovered.add(current)

        # Only parse links from HTML documents and within depth budget.
        if "text/html" not in content_type or depth >= max_depth:
            continue

        for link in extract_html_links(content, base_url=current):
            if not is_internal_link(link, root_url):
                continue
            if not looks_like_catalog_url(link):
                continue
            if link not in visited:
                queue.append((link, depth + 1))

    return sorted(discovered)


def collect_catalog_data(
    sources_file: str = "data/catalog_sources.txt",
    output_dir: str = "data/catalog",
    timeout: int = 20,
    crawl: bool = False,
    crawl_depth: int = 1,
    crawl_max_pages: int = 40,
) -> Dict[str, int]:
    seed_sources = load_sources(sources_file)
    sources: List[str] = []
    crawl_expanded = 0
    if crawl:
        for url in seed_sources:
            sources.append(url)
            expanded = crawl_catalog_links(
                root_url=url,
                timeout=timeout,
                max_depth=crawl_depth,
                max_pages=crawl_max_pages,
            )
            # Include crawl results; set keeps deterministic uniqueness.
            sources = sorted(set(sources + expanded))
            crawl_expanded += max(0, len(expanded) - 1)
    else:
        sources = seed_sources

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    downloaded = 0
    failed = 0

    for url in sources:
        try:
            content, headers = download_url(url, timeout=timeout)
            ext = infer_extension(url, headers["content_type"])
            filename = build_filename(url, ext)
            target = out_dir / filename
            target.write_bytes(content)
            downloaded += 1
            records.append(
                {
                    "url": url,
                    "status": headers.get("status", "200"),
                    "content_type": headers.get("content_type", ""),
                    "saved_path": str(target),
                    "error": "",
                }
            )
            print(f"Downloaded: {url} -> {target}")
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            failed += 1
            records.append(
                {
                    "url": url,
                    "status": "",
                    "content_type": "",
                    "saved_path": "",
                    "error": str(exc),
                }
            )
            print(f"Failed: {url} -> {exc}")

    manifest = out_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=True) + "\n")

    return {
        "total": len(sources),
        "downloaded": downloaded,
        "failed": failed,
        "crawl_expanded": crawl_expanded,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download university catalog HTML/PDF URLs into data folder."
    )
    parser.add_argument(
        "--sources-file",
        default="data/catalog_sources.txt",
        help="Text file with one URL per line",
    )
    parser.add_argument(
        "--output-dir",
        default="data/catalog",
        help="Directory to store downloaded catalog files",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=20,
        help="HTTP timeout in seconds",
    )
    parser.add_argument(
        "--crawl",
        action="store_true",
        help="Crawl internal catalog links from each source URL before download",
    )
    parser.add_argument(
        "--crawl-depth",
        type=int,
        default=1,
        help="Crawl depth from source URLs",
    )
    parser.add_argument(
        "--crawl-max-pages",
        type=int,
        default=40,
        help="Maximum pages to visit per source while crawling",
    )
    args = parser.parse_args()

    result = collect_catalog_data(
        sources_file=args.sources_file,
        output_dir=args.output_dir,
        timeout=args.timeout,
        crawl=args.crawl,
        crawl_depth=args.crawl_depth,
        crawl_max_pages=args.crawl_max_pages,
    )
    print(
        "Finished collection: "
        f"total={result['total']}, downloaded={result['downloaded']}, "
        f"failed={result['failed']}, crawl_expanded={result['crawl_expanded']}"
    )


if __name__ == "__main__":
    main()
