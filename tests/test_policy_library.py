from src.policy.chunker import chunk_document

def test_generic_document_chunking_preserves_source_sections():
    chunks = chunk_document('# Account Rules\n\nA user must verify their account before access is granted.\n\n# Exceptions\n\nAn exception applies to delegated administrators.')
    assert [x['section'] for x in chunks] == ['Account Rules', 'Exceptions']
    assert 'verify their account' in chunks[0]['text']
    assert 'delegated administrators' in chunks[1]['text']
