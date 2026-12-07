"""Heading/paragraph-aware chunking; keeps local policy conditions together."""
import re

def _sections(text: str):
    lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
    sections, heading, buf = [], 'Document', []
    def flush():
        nonlocal buf
        body = '\n'.join(buf).strip()
        if body: sections.append((heading, body))
        buf = []
    for line in lines:
        s = line.strip()
        is_heading = bool(s and len(s) < 150 and (s.startswith('#') or (len(s) < 90 and (s.isupper() or re.match(r'^(\d+(\.\d+)*[.)]?\s+|[A-Z][.)]\s+)', s)))))
        if is_heading:
            flush(); heading = s.lstrip('#').strip()
        elif not s:
            if buf and buf[-1] != '': buf.append('')
        else: buf.append(s)
    flush()
    return sections or [('Document', text.strip())]

def chunk_document(text: str, max_chars=1800, overlap_chars=220):
    """Return text chunks with section labels; avoid cutting paragraphs where possible."""
    chunks = []
    for heading, body in _sections(text):
        paragraphs = [p.strip() for p in re.split(r'\n\s*\n', body) if p.strip()]
        current = ''
        for para in paragraphs:
            if len(para) > max_chars:
                if current: chunks.append((heading, current)); current = ''
                start = 0
                while start < len(para):
                    end = min(start + max_chars, len(para))
                    if end < len(para):
                        cut = para.rfind(' ', start, end)
                        if cut > start + max_chars // 2: end = cut
                    chunks.append((heading, para[start:end].strip()))
                    if end >= len(para): break
                    start = max(start + 1, end - overlap_chars)
                continue
            candidate = f'{current}\n\n{para}'.strip() if current else para
            if len(candidate) <= max_chars: current = candidate
            else:
                if current: chunks.append((heading, current))
                tail = current[-overlap_chars:] if current else ''
                current = f'{tail}\n{para}'.strip() if tail and len(tail) + len(para) + 1 <= max_chars else para
        if current: chunks.append((heading, current))
    return [{'section': h, 'text': t} for h, t in chunks if t.strip()]
