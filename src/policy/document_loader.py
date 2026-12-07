"""Source-agnostic policy/document ingestion and extraction."""
from pathlib import Path
from bs4 import BeautifulSoup
import csv, json

SUPPORTED = {'.pdf', '.docx', '.txt', '.md', '.html', '.htm', '.json', '.csv'}

def extract_text(path: str | Path) -> str:
    path = Path(path); ext = path.suffix.lower()
    if ext == '.pdf':
        import fitz
        with fitz.open(path) as doc:
            return '\n\n'.join(page.get_text('text') for page in doc)
    if ext == '.docx':
        from docx import Document
        doc = Document(path)
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            parts.extend(' | '.join(c.text.strip() for c in row.cells) for row in table.rows)
        return '\n\n'.join(parts)
    raw = path.read_text(encoding='utf-8-sig', errors='replace')
    if ext in {'.html', '.htm'}:
        soup = BeautifulSoup(raw, 'html.parser')
        for tag in soup(['script', 'style', 'nav', 'footer', 'header']): tag.decompose()
        return soup.get_text('\n', strip=True)
    if ext == '.json':
        try:
            obj = json.loads(raw)
            return json.dumps(obj, ensure_ascii=False, indent=2)
        except json.JSONDecodeError:
            return raw
    if ext == '.csv':
        rows = list(csv.reader(raw.splitlines()))
        return '\n'.join(' | '.join(cell.strip() for cell in row) for row in rows)
    return raw
