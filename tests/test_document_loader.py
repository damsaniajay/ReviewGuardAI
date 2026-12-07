from src.policy.document_loader import extract_text

def test_extract_txt(tmp_path):
    p = tmp_path / 'guideline.txt'; p.write_text('Policy heading\n\nPolicy body', encoding='utf-8')
    assert 'Policy body' in extract_text(p)
