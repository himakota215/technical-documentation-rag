"""Phase 3: split section records into chunks that fit the embedding model."""
import json
import re
from itertools import groupby
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

IN = Path("data/processed/documents.json")
OUT = Path("data/processed")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 220  # model limit is 256, including special tokens
OVERLAP = 40
FENCE = "```"


def text_splitter(count, size):
    return RecursiveCharacterTextSplitter(
        chunk_size=size, chunk_overlap=min(OVERLAP, size // 4),
        length_function=count)


def split_code(block, count, size):
    """Split long code between lines, keeping indentation and fences."""
    size -= count(f"{FENCE}\n{FENCE}")
    pieces, current, used = [], [], 0
    for line in block[len(FENCE) + 1:-len(FENCE) - 1].split("\n"):
        parts = ([line] if count(line) <= size
                 else text_splitter(count, size).split_text(line))
        for part in parts:
            n = count(part)
            if current and used + n > size:
                pieces.append("\n".join(current))
                current, used = [], 0
            current.append(part)
            used += n
    if current:
        pieces.append("\n".join(current))
    return [f"{FENCE}\n{p}\n{FENCE}" for p in pieces]


def to_units(content, count, size):
    """Break a section into paragraphs and whole code blocks."""
    units = []
    for part in re.split(rf"({FENCE}\n.*?\n{FENCE})", content, flags=re.S):
        is_code = part.startswith(FENCE)
        for block in ([part] if is_code else part.split("\n\n")):
            if not block.strip():
                continue
            if count(block) <= size:
                units.append(block)
            elif is_code:
                units.extend(split_code(block, count, size))
            else:
                units.extend(text_splitter(count, size).split_text(block))
    return units


def pack(units, count, size):
    """Fill chunks with units, repeating a short last unit as overlap."""
    chunks, current, used = [], [], 0
    for unit in units:
        n = count(unit)
        if current and used + n > size:
            chunks.append("\n\n".join(current))
            last = current[-1]
            m = count(last)
            # allow a longer overlap when it is the explanation of a code block
            limit = OVERLAP * 2 if unit.startswith(FENCE) else OVERLAP
            if not last.startswith(FENCE) and m <= limit and m + n <= size:
                current, used = [last], m
            else:
                current, used = [], 0
        current.append(unit)
        used += n
    if current:
        chunks.append("\n\n".join(current))
    return chunks


def make_chunk(record, chunk_id, text, section):
    keys = ("technology", "title", "source_url", "version")
    return {"chunk_id": chunk_id, **{k: record[k] for k in keys},
            "section": section, "text": text}


def structure_chunks(records, count):
    chunks = []
    for record in records:
        header = record["section"] or record["title"]
        size = max(CHUNK_SIZE - count(header), 80)
        units = to_units(record["content"], count, size)
        for i, body in enumerate(pack(units, count, size)):
            chunks.append(make_chunk(record, f"{record['id']}/{i}",
                                     f"{header}\n\n{body}", record["section"]))
    return chunks


def plain_chunks(records, count):
    """Baseline: split each whole page, ignoring section and code boundaries."""
    chunks = []
    splitter = text_splitter(count, CHUNK_SIZE)
    for url, group in groupby(records, key=lambda r: r["source_url"]):
        group = list(group)
        page = "\n\n".join(f"{r['section']}\n{r['content']}" for r in group)
        for i, text in enumerate(splitter.split_text(page)):
            chunks.append(make_chunk(group[0], f"{url}#plain{i}", text, ""))
    return chunks


def main():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False,
                                    verbose=False))

    records = json.loads(IN.read_text(encoding="utf-8"))
    for filename, build in (("chunks.json", structure_chunks),
                            ("chunks_plain.json", plain_chunks)):
        chunks = build(records, count)
        (OUT / filename).write_text(
            json.dumps(chunks, indent=2, ensure_ascii=False), encoding="utf-8")
        sizes = [count(c["text"]) for c in chunks]
        print(f"{filename}: {len(chunks)} chunks, largest {max(sizes)} tokens, "
              f"{sum(s > 254 for s in sizes)} over the limit")


if __name__ == "__main__":
    main()