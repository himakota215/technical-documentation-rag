"""Download documentation pages and record their source URLs."""
import json
import time
import zipfile
from io import BytesIO
from pathlib import Path, PurePosixPath

import requests

RAW = Path("data/raw")
PAGES = {
    "java": [
        "https://dev.java/learn/language/oop/classes-objects/",
        "https://dev.java/learn/language/oop/classes-objects/creating-classes/",
        "https://dev.java/learn/language/oop/classes-objects/defining-methods/",
        "https://dev.java/learn/language/oop/classes-objects/defining-constructors/",
        "https://dev.java/learn/language/oop/classes-objects/calling-methods-constructors/",
        "https://dev.java/learn/language/oop/classes-objects/creating-objects/",
        "https://dev.java/learn/language/oop/classes-objects/more-on-classes/",
        "https://dev.java/learn/language/oop/classes-objects/nested-classes/",
        "https://dev.java/learn/language/oop/classes-objects/enums/",
        "https://dev.java/learn/language/oop/classes-objects/design-best-practices/",
    ],
    "react": [
        "https://react.dev/learn",
        "https://react.dev/reference/react/useState",
        "https://react.dev/reference/react/useEffect",
    ],
    "spring_boot": [
        "https://docs.spring.io/spring-boot/reference/using/"
        "spring-beans-and-dependency-injection.html",
        "https://docs.spring.io/spring-boot/reference/using/auto-configuration.html",
        "https://docs.spring.io/spring-boot/reference/using/structuring-your-code.html",
        "https://docs.spring.io/spring-boot/reference/using/configuration-classes.html",
        "https://docs.spring.io/spring-boot/reference/using/"
        "using-the-springbootapplication-annotation.html",
        "https://docs.spring.io/spring-boot/reference/features/external-config.html",
        "https://docs.spring.io/spring-boot/reference/features/profiles.html",
        "https://docs.spring.io/spring-boot/reference/features/spring-application.html",
        "https://docs.spring.io/spring-boot/reference/web/servlet.html",
    ],
}
PYTHON_ARCHIVE = (
    "https://docs.python.org/3.15/archives/python-3.15-docs-html.zip"
)
HEADERS = {"User-Agent": "technical-documentation-rag"}


def download_python_docs():
    response = requests.get(PYTHON_ARCHIVE, timeout=60, headers=HEADERS)
    response.raise_for_status()
    folder = RAW / "python"
    prefix = "python-3.15-docs-html"
    saved = 0
    with zipfile.ZipFile(BytesIO(response.content)) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if (len(path.parts) < 3 or path.parts[0] != prefix
                    or path.parts[1] not in {"tutorial", "library"}
                    or path.suffix.lower() != ".html"
                    or ".." in path.parts):
                continue
            destination = folder.joinpath(*path.parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.read(member))
            saved += 1
    if not saved:
        raise RuntimeError("The Python documentation archive contained no pages.")
    print(f"saved {saved} Python documentation pages")


def download_pages(tech, urls):
    folder = RAW / tech
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {}
    failures = []
    for url in urls:
        name = url.rstrip("/").split("/")[-1]
        if not name.endswith(".html"):
            name += ".html"
        try:
            response = requests.get(url, timeout=30, headers=HEADERS)
            response.raise_for_status()
        except requests.RequestException as error:
            failures.append(url)
            print(f"FAILED {url}: {error}")
            continue
        (folder / name).write_bytes(response.content)
        manifest[name] = url
        print(f"saved {tech}/{name} ({len(response.content)} bytes)")
        time.sleep(1)
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return failures


def main():
    failures = []
    for tech, urls in PAGES.items():
        failures.extend(download_pages(tech, urls))
    try:
        download_python_docs()
    except (requests.RequestException, zipfile.BadZipFile, RuntimeError) as error:
        failures.append(PYTHON_ARCHIVE)
        print(f"FAILED {PYTHON_ARCHIVE}: {error}")
    if failures:
        raise SystemExit(f"Failed to download {len(failures)} documentation source(s).")


if __name__ == "__main__":
    main()
