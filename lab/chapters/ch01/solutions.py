"""حلول تمارين الفصل الأول البرمجية. حاول بنفسك قبل القراءة."""
import re

from mini_bpe import FIRST_MERGE, encode, merge, to_bytes, train


def encode_in_order(text, merges):
    """التمرين 7: تطبيق القواعد بترتيبها مرة واحدة لكل قاعدة."""
    ids = to_bytes(text)
    for r, pair in enumerate(merges):
        ids = merge(ids, pair, FIRST_MERGE + r)
    return ids


def split_words(text):
    """قطع لا يعبرها الدمج: مسافة اختيارية ثم كلمة، أو ما عدا ذلك."""
    return re.findall(r" ?\w+|[^\w]", text)


def train_word_bounded(texts, vocab_size):
    """التمرين 8: نجعل كل قطعة وثيقة مستقلة، فلا يعبر الدمج حدودها."""
    return train([w for t in texts for w in split_words(t)], vocab_size)


def encode_word_bounded(text, merges):
    return [i for w in split_words(text) for i in encode(w, merges)]
