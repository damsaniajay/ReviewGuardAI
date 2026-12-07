"""Hybrid retrieval: vector similarity + lexical matching + reciprocal-rank fusion."""
import re
from collections import defaultdict
import chromadb
from src.config import settings
from src.policy.indexer import COLLECTION, _embedding, _client

STOP = {'the','and','for','that','with','this','from','are','was','were','you','your','has','have','had','not','but','can','may','will','shall','into','about','only'}
def terms(text): return [x for x in re.findall(r'[a-zA-Z0-9_]+', text.lower()) if len(x)>2 and x not in STOP]

def retrieve(query, scope=None, organization=None, top_k=None, source_ids=None, session_id="", api_key=None, provider=None, embedding_model=None):
    top_k = top_k or settings.retrieval_top_k
    try:
        collection = _client().get_collection(COLLECTION)
    except Exception: return []
    if collection.count() == 0: return []
    # session_id is always applied (not conditional like the other filters) so a query never
    # reads another session's indexed documents, even by accident.
    filters = [{'is_active': 'true'}, {'session_id': str(session_id or '')}]
    if source_ids: filters.append({'source_id': {'$in': source_ids}})
    if scope: filters.append({'jurisdiction': scope})
    if organization: filters.append({'organization': organization})
    where = filters[0] if len(filters) == 1 else {'$and': filters}
    candidate_n = min(max(top_k * 4, 20), collection.count())
    query_embeddings = _embedding([query], api_key=api_key, provider=provider, embedding_model=embedding_model)
    vector_args = {'query_texts': [query], 'n_results': candidate_n}
    if query_embeddings is not None:
        vector_args.pop('query_texts'); vector_args['query_embeddings'] = query_embeddings
    if where: vector_args['where'] = where
    vector = collection.query(**vector_args)
    vector_ids = vector.get('ids', [[]])[0]
    vector_docs = vector.get('documents', [[]])[0]
    vector_metas = vector.get('metadatas', [[]])[0]
    vector_dist = vector.get('distances', [[]])[0]
    vector_rows = {cid: {'chunk_id':cid,'text':doc,'metadata':meta,'vector_distance':dist}
                   for cid,doc,meta,dist in zip(vector_ids,vector_docs,vector_metas,vector_dist)}
    # Lexical ranking over the same scoped corpus; BM25-style term frequency/IDF scoring.
    get_args = {'include':['documents','metadatas']}
    if where: get_args['where'] = where
    corpus = collection.get(**get_args)
    qterms = terms(query); qset = set(qterms)
    lexical_scores = []
    docs = corpus.get('documents') or []; metas = corpus.get('metadatas') or []; ids = corpus.get('ids') or []
    n = max(len(docs), 1)
    df = defaultdict(int)
    tokenized = []
    for doc in docs:
        ts = terms(doc); tokenized.append(ts)
        for t in set(ts): df[t] += 1
    for cid, doc, meta, ts in zip(ids, docs, metas, tokenized):
        tf = defaultdict(int)
        for t in ts: tf[t] += 1
        score = sum((tf[t] / (tf[t] + 1.2)) * (1 + __import__('math').log((n + 1) / (df[t] + 1))) for t in qset)
        if score > 0: lexical_scores.append((cid, score, doc, meta))
    lexical_scores.sort(key=lambda x:x[1], reverse=True)
    fused = defaultdict(float); rows = dict(vector_rows)
    for rank,cid in enumerate(vector_ids,1): fused[cid] += 1/(60+rank)
    for rank,(cid,score,doc,meta) in enumerate(lexical_scores[:candidate_n],1):
        fused[cid] += 1/(60+rank)
        rows.setdefault(cid, {'chunk_id':cid,'text':doc,'metadata':meta,'vector_distance':None})
    ranked = sorted(fused, key=fused.get, reverse=True)[:candidate_n]
    candidates = [{**rows[cid], 'retrieval_score': fused[cid]} for cid in ranked]
    # Optional cross-encoder reranker; RRF remains the deterministic fallback.
    if settings.reranker_model:
        try:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(settings.reranker_model)
            pairs = [(query, x['text']) for x in candidates]
            scores = model.predict(pairs)
            candidates = [x for _, x in sorted(zip(scores, candidates), key=lambda z: float(z[0]), reverse=True)]
            for score, item in zip(sorted(scores, reverse=True), candidates): item['rerank_score'] = float(score)
        except Exception:
            pass
    # Abstain on weak matches rather than filling top-k with unrelated chunks.
    if candidates:
        best = candidates[0]
        lexical_hit = any(set(qterms).intersection(set(terms(x['text']))) for x in candidates[:top_k])
        distance = best.get('vector_distance')
        if not lexical_hit and distance is not None and float(distance) > settings.max_vector_distance:
            return []
    top_k_candidates = candidates[:top_k]
    # Relative floor: drop results scoring well below the top hit, even if they clear the absolute
    # cutoff above. Keeps "topically adjacent but not actually relevant" chunks out of the context.
    if top_k_candidates:
        top_score = top_k_candidates[0]["retrieval_score"]
        if top_score > 0:
            top_k_candidates = [c for c in top_k_candidates if c["retrieval_score"] >= settings.relative_score_floor * top_score]
    return top_k_candidates
