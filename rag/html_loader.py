"""Phase 2: turn raw HTML into section-level JSON records."""
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag
from bs4.element import PreformattedString

RAW = Path("data/raw")
OUT = Path("data/processed/documents.json")
PYTHON_FOLDERS = ("tutorial", "library")  # widen this later if needed

NOISE = ("script, style, nav, header, footer, aside, noscript, svg, button, "
         "form, a.headerlink, .sphinxsidebar, .related, .toc")
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
BLOCKS = {"p", "div", "section", "article", "ul", "ol", "li", "dl", "dt", "dd",
          "table", "tr", "blockquote"}


def clean(text):
    return re.sub(r"\s+", " ", text).strip()


def code_text(pre):
    """Return code with its line breaks and indentation intact."""
    lines = pre.select(".cm-line")  # editor-style markup: one element per line
    if lines:
        return "\n".join(line.get_text() for line in lines)
    for br in pre.find_all("br"):
        br.replace_with("\n")
    return pre.get_text().strip("\n")


def extract_sections(root):
    """Walk the tree in reading order, grouping content under headings."""
    sections, stack, blocks, inline = [], [], [], []
    has_code = False

    def flush_text():
        text = clean("".join(inline))
        if text:
            blocks.append(text)
        inline.clear()

    def flush_section():
        nonlocal has_code
        flush_text()
        if blocks:
            sections.append({
                "section": " > ".join(title for _, title in stack),
                "content": "\n\n".join(blocks),
                "has_code": has_code,
            })
        blocks.clear()
        has_code = False

    def walk(node):
        nonlocal has_code
        for child in node.children:
            if isinstance(child, PreformattedString):  # comments, doctype
                continue
            if isinstance(child, NavigableString):
                inline.append(str(child))
            elif not isinstance(child, Tag):
                continue
            elif child.name in HEADINGS:
                flush_section()
                level = int(child.name[1])
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, clean(child.get_text())))
            elif child.name == "pre":
                flush_text()
                code = code_text(child)
                if code.strip():
                    blocks.append(f"```\n{code}\n```")
                    has_code = True
            elif child.name in BLOCKS:
                flush_text()
                walk(child)
                flush_text()
            elif child.name in ("td", "th"):
                walk(child)
                inline.append(" ")
            elif child.name == "br":
                inline.append(" ")
            else:  # inline tags: a, code, em, span ...
                walk(child)

    walk(root)
    flush_section()
    return sections


def find_version(tech, page_title):
    patterns = {"python": r"Python (\d+\.\d+(?:\.\d+)?)",
                "spring_boot": r"Spring Boot (\d+\.\d+(?:\.\d+)?)"}
    match = re.search(patterns.get(tech, r"(?!)"), page_title)
    return match.group(1) if match else "unknown"


def parse_file(path, tech, url):
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    page_title = clean(soup.title.get_text()) if soup.title else path.stem
    if not url:
        link = soup.find("link", rel="canonical")
        url = link.get("href") if link else ""

    # Pick the main content area, most specific first
    root = None
    for selector in ("div[role=main]", "article", "main", "body"):
        root = soup.select_one(selector)
        if root:
            break
    if root is None:
        return []
        # Put each tab's language name next to its own code
    for panel in root.select(".tabpanel"):
        label = root.find(id=panel.get("aria-labelledby", ""))
        if label:
            note = soup.new_tag("p")
            note.string = f"Language: {label.get_text(strip=True)}"
            panel.insert(0, note)
    for tablist in root.select(".tablist"):
        tablist.extract()
    for tag in root.select(NOISE):
        tag.extract()

    h1 = root.find("h1")
    title = clean(h1.get_text()) if h1 else page_title
    version = find_version(tech, page_title)
    return [{
        "id": f"{tech}/{path.stem}/{i}",
        "technology": tech,
        "title": title,
        "source_url": url,
        "version": version,
        "file": path.as_posix(),
        **section,
    } for i, section in enumerate(extract_sections(root))]


def load_all(raw=RAW):
    records = []
    for tech in ("python", "java", "react", "spring_boot"):
        folder = raw / tech
        manifest_path = folder / "manifest.json"
        manifest = (json.loads(manifest_path.read_text())
                    if manifest_path.exists() else {})
        for path in sorted(folder.rglob("*.html")):
            rel = path.relative_to(folder)
            url = manifest.get(path.name, "")
            if tech == "python":
                # the zip extracts into a python-3.x-docs-html/ folder
                parts = rel.parts
                if parts[0].startswith("python-"):
                    parts = parts[1:]
                if not parts or parts[0] not in PYTHON_FOLDERS:
                    continue
                url = "https://docs.python.org/3/" + "/".join(parts)
            found = parse_file(path, tech, url)
            if not found:
                print(f"WARNING: no content in {path}")
            records.extend(found)
        print(f"{tech}: {sum(r['technology'] == tech for r in records)} sections")
    return records


if __name__ == "__main__":
    records = load_all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(records, indent=2, ensure_ascii=False),
                   encoding="utf-8")
    print(f"wrote {len(records)} records to {OUT}")
