"""Persistent source-agnostic vector indexing."""
from pathlib import Path
import hashlib, json
from datetime import datetime, timezone
import chromadb
from src.config import settings
from src.policy.chunker import chunk_document
from src.policy.document_loader import extract_text

COLLECTION = 'reviewguard_chunks'

def _client():
    Path(settings.chroma_dir).mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=settings.chroma_dir)

def _embedding(texts, api_key=None, provider=None, embedding_model=None):
    """provider picks which embedding API to use ('openai'/'gemini'); api_key, if given (a
    per-session key entered in the UI), always overrides the server-wide settings default for
    that provider - required so concurrent clients embed with their own key, never each other's.
    embedding_model similarly overrides the server-wide model name, so a client can pin a working
    model from the UI without a server-side .env change. When provider is omitted, falls back to
    whichever provider has a server-wide key configured (legacy single-key/local-dev behavior).
    Caution (not enforced here): if a session changes its embedding model between ingesting a
    document and querying it, vector dimensions can mismatch and retrieval will fail or error -
    pick one embedding model per session and keep it for that session's lifetime."""
    effective_provider = provider or ('openai' if settings.openai_api_key else 'gemini' if settings.gemini_api_key else None)
    if effective_provider == 'openai':
        key = api_key or settings.openai_api_key
        if not key: return None
        from openai import OpenAI
        client = OpenAI(api_key=key)
        out = []
        for i in range(0, len(texts), 64):
            response = client.embeddings.create(model=embedding_model or settings.embedding_model, input=texts[i:i+64])
            out.extend([x.embedding for x in response.data])
        return out
    if effective_provider == 'gemini':
        key = api_key or settings.gemini_api_key
        if not key: return None
        from google import genai
        client = genai.Client(api_key=key)
        out = []
        for i in range(0, len(texts), 64):
            response = client.models.embed_content(model=embedding_model or settings.gemini_embedding_model, contents=texts[i:i+64])
            out.extend([e.values for e in response.embeddings])
        return out
    return None  # Chroma's configured default embedding function

def ingest_document(path, metadata=None, api_key=None, provider=None, embedding_model=None):
    path = Path(path); metadata = metadata or {}
    session_id = str(metadata.get('session_id') or '')
    if path.suffix.lower() not in {'.pdf','.docx','.txt','.md','.html','.htm','.json','.csv'}:
        raise ValueError(f'Unsupported file type: {path.suffix}')
    text = extract_text(path)
    if not text.strip(): raise ValueError('No readable text found in document.')
    # session_id folded into the hash so two sessions uploading a same-named/same-version/same-text
    # document never collide on one source_id and overwrite each other's record.
    source_id = str(metadata.get('source_id') or hashlib.sha256((session_id+str(path.name)+str(metadata.get('version',''))+text).encode()).hexdigest()[:16])
    chunks = chunk_document(text, settings.chunk_size, settings.chunk_overlap)
    client = _client()
    try: collection = client.get_collection(COLLECTION)
    except Exception: collection = client.create_collection(COLLECTION, metadata={'hnsw:space':'cosine'})
    # Mark earlier versions of the same logical source inactive; preserve them for audit.
    # Scoped by session_id too, so one session re-uploading a same-named document never touches
    # another session's identically-named document.
    logical_key = {'source_name': str(metadata.get('source_name') or path.name),
                   'organization': str(metadata.get('organization') or ''),
                   'jurisdiction': str(metadata.get('jurisdiction') or ''),
                   'session_id': session_id}
    try:
        old = collection.get(where={'$and': [
            {'source_name': logical_key['source_name']},
            {'organization': logical_key['organization']},
            {'jurisdiction': logical_key['jurisdiction']},
            {'session_id': logical_key['session_id']},
        ]}, include=['metadatas'])
        if old.get('ids'):
            old_metas = [dict(m, is_active='false') for m in (old.get('metadatas') or [])]
            collection.update(ids=old['ids'], metadatas=old_metas)
            for old_source_id in {m.get('source_id') for m in (old.get('metadatas') or []) if m.get('source_id')}:
                old_record_path = Path(settings.source_dir) / f'{old_source_id}.json'
                if old_record_path.exists():
                    try:
                        old_record = json.loads(old_record_path.read_text(encoding='utf-8'))
                        old_record.setdefault('metadata', {})['is_active'] = False
                        old_record_path.write_text(json.dumps(old_record, ensure_ascii=False, indent=2), encoding='utf-8')
                    except Exception: pass
    except Exception: pass
    try: collection.delete(where={'source_id': source_id})
    except Exception: pass
    ids, docs, metas = [], [], []
    for i, chunk in enumerate(chunks):
        chunk_id = f'{source_id}:{i:05d}'
        ids.append(chunk_id); docs.append(f"{chunk['section']}\n{chunk['text']}")
        metas.append({
            'source_id': source_id, 'source_name': str(metadata.get('source_name') or path.name),
            'session_id': session_id,
            'source_type': path.suffix.lower().lstrip('.'), 'section': chunk['section'][:500],
            'jurisdiction': str(metadata.get('jurisdiction') or ''),
            'organization': str(metadata.get('organization') or ''),
            'version': str(metadata.get('version') or ''),
            'effective_date': str(metadata.get('effective_date') or ''),
            'source_url': str(metadata.get('source_url') or ''),
            'is_authoritative': str(bool(metadata.get('is_authoritative', False))), 'is_active': 'true',
            'chunk_index': i, 'chunk_count': len(chunks),
        })
    for i in range(0, len(ids), 100):
        batch_docs = docs[i:i+100]; embeddings = _embedding(batch_docs, api_key=api_key, provider=provider, embedding_model=embedding_model)
        args = {'ids': ids[i:i+100], 'documents': batch_docs, 'metadatas': metas[i:i+100]}
        if embeddings is not None: args['embeddings'] = embeddings
        collection.add(**args)
    # Keep original extracted text and ingestion metadata for audit/re-indexing.
    source_dir = Path(settings.source_dir); source_dir.mkdir(parents=True, exist_ok=True)
    metadata['is_active'] = True
    record = {'source_id': source_id, 'metadata': metadata, 'file_name': path.name, 'chunk_count': len(chunks), 'text': text, 'ingested_at': datetime.now(timezone.utc).isoformat()}
    (source_dir / f'{source_id}.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    return {'source_id': source_id, 'source_name': metadata.get('source_name') or path.name, 'chunk_count': len(chunks), 'characters': len(text)}

def _record_session_id(record):
    return str(record.get('metadata', {}).get('session_id') or '')

def rebuild_policy_index(session_id="", api_key=None, provider=None, embedding_model=None):
    """Rebuild only THIS session's chunks. Deliberately never deletes the whole shared collection
    (client.delete_collection) - doing so would wipe every concurrent session's data at once."""
    session_id = str(session_id or '')
    client = _client()
    try:
        collection = client.get_collection(COLLECTION)
        collection.delete(where={'session_id': session_id})
    except Exception: pass
    # Re-ingest this session's saved source text records without requiring original uploaded files.
    source_dir = Path(settings.source_dir); source_dir.mkdir(parents=True, exist_ok=True)
    results = []
    records = []
    for record_path in source_dir.glob('*.json'):
        try:
            record = json.loads(record_path.read_text(encoding='utf-8'))
            if _record_session_id(record) == session_id:
                records.append((record_path, record))
        except Exception: continue
    latest = {}
    for record_path, record in sorted(records, key=lambda x: x[0].stat().st_mtime):
        meta = record.get('metadata', {})
        if meta.get('is_active', True):
            key = (meta.get('source_name') or record.get('file_name'), meta.get('organization', ''), meta.get('jurisdiction', ''))
            latest[key] = (record_path, record)
    for record_path, record in latest.values():
        temp = source_dir / f".{record['source_id']}.txt"
        temp.write_text(record['text'], encoding='utf-8')
        try:
            results.append(ingest_document(temp, {**record.get('metadata', {}), 'source_id': record['source_id'],
                            'source_name': record.get('metadata', {}).get('source_name') or record.get('file_name')},
                            api_key=api_key, provider=provider, embedding_model=embedding_model))
        finally: temp.unlink(missing_ok=True)
    return sum(x['chunk_count'] for x in results)

def list_sources(session_id=""):
    session_id = str(session_id or '')
    source_dir = Path(settings.source_dir); source_dir.mkdir(parents=True, exist_ok=True)
    output = []
    for p in source_dir.glob('*.json'):
        try:
            r = json.loads(p.read_text(encoding='utf-8'))
            if _record_session_id(r) != session_id: continue
            output.append({'source_id': r['source_id'], 'source_name': r.get('metadata', {}).get('source_name') or r.get('file_name'),
                           'chunk_count': r.get('chunk_count', 0), 'version': r.get('metadata', {}).get('version', ''),
                           'jurisdiction': r.get('metadata', {}).get('jurisdiction', ''), 'is_active': r.get('metadata', {}).get('is_active', True)})
        except Exception: continue
    return sorted(output, key=lambda x: x['source_name'] or '')

def delete_source(source_id, session_id=""):
    """Delete one ingested source and all of its indexed chunks - only if it belongs to the
    calling session, so one session can never delete another's source by guessing its id."""
    if not source_id or '/' in source_id or '\\' in source_id or '..' in source_id:
        raise ValueError('Invalid source identifier')
    session_id = str(session_id or '')
    record = Path(settings.source_dir) / f'{source_id}.json'
    if record.exists():
        try:
            if _record_session_id(json.loads(record.read_text(encoding='utf-8'))) != session_id:
                raise ValueError('Source does not belong to this session.')
        except ValueError: raise
        except Exception: pass
    client = _client()
    try:
        collection = client.get_collection(COLLECTION)
        collection.delete(where={'source_id': source_id})
    except Exception: pass
    record = Path(settings.source_dir) / f'{source_id}.json'
    if record.exists(): record.unlink()
    return True
