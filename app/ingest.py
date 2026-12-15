import re
from pathlib import Path
from pypdf import PdfReader
from . import config


class IngestError(Exception):
    pass


def safe_name(name):
    base = Path((name or "").replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]", "_", base)
    if not base.lower().endswith(".pdf") or len(base) <= 4:
        raise IngestError("Only .pdf files are allowed")
    return base


def check_pdf(data):
    if len(data) > config.MAX_UPLOAD_MB * 1024 * 1024:
        raise IngestError(f"File is larger than {config.MAX_UPLOAD_MB} MB")
    if not data.startswith(b"%PDF"):
        raise IngestError("File is not a valid PDF")


def read_pdf(path):
    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise IngestError("Encrypted PDFs are not supported")
        if len(reader.pages) > config.MAX_PAGES:
            raise IngestError(f"PDF has more than {config.MAX_PAGES} pages")
        pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
    except IngestError:
        raise
    except Exception:
        raise IngestError("Could not read this PDF")
    if not any(text for _, text in pages):
        raise IngestError("No extractable text found (scanned PDF?)")
    return pages


def chunk_pages(doc, pages, size=config.CHUNK_WORDS, overlap=config.CHUNK_OVERLAP):
    chunks = []
    step = size - overlap
    for page_no, text in pages:
        words = text.split()
        for n, start in enumerate(range(0, len(words), step)):
            piece = words[start:start + size]
            if len(piece) < 20 and n > 0:
                continue
            chunks.append({
                "id": f"{doc}-p{page_no}-{n}",
                "doc": doc,
                "page": page_no,
                "text": " ".join(piece),
            })
    return chunks