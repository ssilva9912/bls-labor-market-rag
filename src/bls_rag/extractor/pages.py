"""Read one page of a report PDF as text, for the extractor."""
from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

from bls_rag.paths import PDF_DIR


@lru_cache(maxsize=64)
def page_text(filename: str, page: int, pdf_dir: Path = PDF_DIR) -> str:
    """The text of one page (counted from 1) of a PDF in the corpus, or of any PDF path."""
    from pypdf import PdfReader
    logging.getLogger('pypdf').setLevel(logging.ERROR)   # harmless font warnings
    path = Path(filename)
    path = path if path.is_file() else pdf_dir / filename
    reader = PdfReader(path)
    if not 1 <= page <= len(reader.pages):
        raise ValueError(f'{path.name} has {len(reader.pages)} pages; page {page} does not exist')
    return reader.pages[page - 1].extract_text() or ''
