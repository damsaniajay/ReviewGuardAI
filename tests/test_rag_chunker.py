from src.policy.chunker import chunk_document

def test_chunker_keeps_heading_and_paragraph_text():
    text = '# Eligibility\n\nThis provision applies only when the request meets the stated condition.\n\n# Exceptions\n\nAn exception applies in the following circumstances.'
    chunks = chunk_document(text, max_chars=500)
    assert len(chunks) == 2
    assert chunks[0]['section'] == 'Eligibility'
    assert 'only when' in chunks[0]['text']
    assert chunks[1]['section'] == 'Exceptions'

def test_chunker_splits_long_paragraph_with_overlap():
    text = ' '.join(f'word{i}' for i in range(300))
    chunks = chunk_document(text, max_chars=300, overlap_chars=50)
    assert len(chunks) > 1
    assert all(len(x['text']) <= 300 for x in chunks)
