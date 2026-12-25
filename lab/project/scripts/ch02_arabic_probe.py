"""مجموعة فحص وصفية ثابتة للعربية: لا تدخل في التدريب أو اختيار القاموس."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from arabic_llm import ByteBPETokenizer

PROBES = (
    ('plain', 'كتب الطالب سؤالا عن النموذج اللغوي.'),
    ('diacritics', 'كَتَبَ الطَّالِبُ سُؤَالًا عَنِ النَّمُوذَجِ اللُّغَوِيِّ.'),
    ('affixes', 'وبالمكتباتِ والجامعاتِ يكتسبُ المتعلمونَ معارفَهم.'),
    ('canonical_precomposed', 'أداةٌ صغيرة'),
    ('canonical_decomposed', 'ا\u0654داةٌ صغيرة'),
    ('arabic_digits', 'العدد ١٢٣٤٥، والعدد 12345.'),
    ('mixed', 'حجم القاموس = vocab_size\nprint(512)'),
    ('whitespace_emoji', 'أهلاً  بالعالم 🌍\n\tسطر جديد!'),
)

def main() -> None:
    path = ROOT / 'artifacts' / 'tokenizer_ch02.json'
    tokenizer = ByteBPETokenizer.load(path)
    baseline = ByteBPETokenizer()
    results = []
    for name, phrase in PROBES:
        base_ids = baseline.encode(phrase)
        ids = tokenizer.encode(phrase)
        assert baseline.decode(base_ids) == phrase
        assert tokenizer.decode(ids) == phrase
        assert len(ids) <= len(base_ids)
        assert all(0 <= i < tokenizer.vocab_size for i in ids)
        row = {
            'probe': name, 'text': phrase, 'codepoints': len(phrase),
            'bytes_utf8': len(phrase.encode('utf-8')), 'byte_baseline_tokens': len(base_ids),
            'selected_content_tokens': len(ids), 'exact_roundtrip': True,
            'tokens_per_codepoint': len(ids) / len(phrase),
        }
        results.append(row)
    assert PROBES[3][1] != PROBES[4][1]
    payload = {
        'scope': 'fixed illustrative probes, not calibration or independent general quality benchmark',
        'tokenizer_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
        'vocab_size': tokenizer.vocab_size,
        'results': results,
    }
    out = ROOT / 'artifacts' / 'ch02_arabic_probes.json'
    out.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + '\n',
                   encoding='utf-8', newline='\n')
    for row in results:
        print(f"{row['probe']}: {row['codepoints']} codepoints; {row['bytes_utf8']} bytes; "
              f"{row['selected_content_tokens']} selected tokens; roundtrip=PASS")

if __name__ == '__main__':
    main()
