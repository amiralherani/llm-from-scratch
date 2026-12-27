"""الملحق ب: شيفرتك على نموذج مفتوح حقيقي، كما كُتب في المتن.

    python open_model.py        # من مجلد lab/chapters/appb

نقرأ أوزان Qwen3-0.6B، وهي ليست أوزاننا، في معمارية الفصل السادس عشر نفسها،
بقطعة واحدة تنقصها: تطبيع الاستعلامات والمفاتيح. وننزّل الملفات مرة واحدة
من صفحة النموذج الرسمية، إلى data/qwen3-0.6b، كما يشرح الملحق.
"""
import json
import math
import re
import struct
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch22"), str(CH / "ch23")]
import pretrain as P  # noqa: E402
from modern import Attention, ModernLM  # noqa: E402
from rmsnorm import RMSNorm  # noqa: E402
from rope import rotate  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # طرفية Windows

HERE = P.LAB / "data/qwen3-0.6b"
URL = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/"
FILES = ["config.json", "tokenizer.json", "model.safetensors", "LICENSE"]
SHA = "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"


def download(folder=HERE):
    """ينزّل الملفات الأربعة إن لم تكن موجودة: نحو 1.5 غيغابايت."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not (folder / name).exists():
            print("downloading", name, flush=True)
            urllib.request.urlretrieve(URL + name, folder / name)
    return folder


def verify(folder=HERE):
    """بصمة SHA-256 لملف الأوزان، كما نشرتها صفحة النموذج، قبل أن نحمّله."""
    import hashlib
    h = hashlib.sha256()
    with open(folder / "model.safetensors", "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest() == SHA


# ---------------------------------------------------------------- الأوزان

DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}


def read_safetensors(path):
    """ملف safetensors بأيدينا: طول الرأس، ثم رأس JSON، ثم البايتات."""
    data = Path(path).read_bytes()
    n = struct.unpack("<Q", data[:8])[0]           # 8 بايتات: طول الرأس
    header = json.loads(data[8:8 + n])
    body = memoryview(data)[8 + n:]
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        t = torch.frombuffer(bytearray(body[a:b]), dtype=DTYPES[info["dtype"]])
        out[name] = t.reshape(info["shape"]).float()
    return out


# ---------------------------------------------------------------- القطعة الناقصة

class QKNormAttention(Attention):
    """انتباه الفصل السادس عشر، وفيه ثلاثة فروق يحتاج إليها Qwen3:

    عرض الرأس مستقل عن d، وتطبيع RMS للاستعلام والمفتاح في كل رأس قبل
    RoPE، وأساس RoPE مليون بدل عشرة آلاف.
    """

    def __init__(self, d, n_heads, n_kv, d_h, base, eps, qk_norm=True):
        nn.Module.__init__(self)
        self.n_heads, self.d_h, self.rope, self.base = n_heads, d_h, True, base
        self.W_q = nn.Linear(d, n_heads * d_h, bias=False)
        self.W_k = nn.Linear(d, n_kv * d_h, bias=False)
        self.W_v = nn.Linear(d, n_kv * d_h, bias=False)
        self.W_o = nn.Linear(n_heads * d_h, d, bias=False)
        self.qk_norm = qk_norm
        self.q_norm, self.k_norm = RMSNorm(d_h, eps), RMSNorm(d_h, eps)

    def forward(self, x, key_mask=None, offset=0):
        B, T, d = x.shape
        heads = lambda z: z.view(B, T, -1, self.d_h).transpose(1, 2)
        q = heads(self.W_q(x))
        k = heads(self.W_k(x))
        v = heads(self.W_v(x))
        if self.qk_norm:                       # الجديد: كل رأس على حدة
            q, k = self.q_norm(q), self.k_norm(k)
        i = torch.arange(self.d_h // 2)
        theta = self.base ** (-2 * i / self.d_h)
        angles = torch.arange(offset, offset + T)[:, None] * theta[None, :]
        cos, sin = angles.cos().to(q.dtype), angles.sin().to(q.dtype)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        group = self.n_heads // k.shape[1]
        k = k.repeat_interleave(group, dim=1)
        v = v.repeat_interleave(group, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, -1)
        return self.W_o(out), None


def config(folder=HERE):
    """إعداد Qwen3 بأسماء الكتاب."""
    c = json.loads((folder / "config.json").read_text())
    return dict(V=c["vocab_size"], d=c["hidden_size"], n_heads=c["num_attention_heads"],
                n_kv=c["num_key_value_heads"], f=c["intermediate_size"],
                L=c["num_hidden_layers"], T_max=c["max_position_embeddings"],
                norm="rms", pos="rope", ffn="swiglu", d_h=c["head_dim"],
                base=c["rope_theta"], eps=c["rms_norm_eps"])


def interleave(w, d_h):
    """صفوف كل رأس من ترتيب Qwen (النصف الأول ثم الثاني) إلى ترتيب الفصل 13 (أزواج)."""
    order = torch.stack([torch.arange(d_h // 2), torch.arange(d_h // 2) + d_h // 2], 1).reshape(-1)
    shape = w.shape
    return w.reshape(-1, d_h, *shape[1:])[:, order].reshape(shape)


NAMES = {"input_layernorm": "norm1", "post_attention_layernorm": "norm2",
         "self_attn.q_proj": "attn.W_q", "self_attn.k_proj": "attn.W_k",
         "self_attn.v_proj": "attn.W_v", "self_attn.o_proj": "attn.W_o",
         "self_attn.q_norm": "attn.q_norm", "self_attn.k_norm": "attn.k_norm",
         "mlp.gate_proj": "ffn.gate", "mlp.up_proj": "ffn.up",
         "mlp.down_proj": "ffn.down"}


def our_name(name):
    """اسم المصفوفة في Qwen3 إلى اسمها في نموذج الفصل السادس عشر."""
    if name == "model.embed_tokens.weight":
        return "emb.weight"
    if name == "model.norm.weight":
        return "norm.weight"
    if name == "lm_head.weight":
        return "head.weight"
    m = re.match(r"model\.layers\.(\d+)\.(.+)\.weight$", name)
    return f"blocks.{m.group(1)}.{NAMES[m.group(2)]}.weight"


def load(folder=HERE, permute=True, qk_norm=True):
    """نموذج الفصل السادس عشر، بأوزان Qwen3-0.6B."""
    cfg = config(folder)
    torch.manual_seed(0)
    with torch.device("meta"):                # لا نحجز ذاكرة لأوزان سنستبدلها
        model = ModernLM(cfg)
        for block in model.blocks:
            block.attn = QKNormAttention(cfg["d"], cfg["n_heads"], cfg["n_kv"],
                                         cfg["d_h"], cfg["base"], cfg["eps"], qk_norm)
    state = {}
    for name, w in read_safetensors(folder / "model.safetensors").items():
        if name == "lm_head.weight":          # نسخة من جدول التضمين: نربطهما
            continue
        ours = our_name(name)
        if permute and re.search(r"attn\.(W_q|W_k|q_norm|k_norm)", ours):
            w = interleave(w, cfg["d_h"])
        state[ours] = w
    state["head.weight"] = state["emb.weight"]
    model.load_state_dict(state, assign=True, strict=True)
    model.head.weight = model.emb.weight      # مصفوفة واحدة، لا نسختان
    for m in model.modules():
        if isinstance(m, RMSNorm):
            m.eps = cfg["eps"]
    return model.eval()


# ---------------------------------------------------------------- المُجزِّئ

def bytes_to_unicode():
    """جدول GPT-2: لكل بايت حرف يُطبع، فتُكتب الدمجات نصًا."""
    keep = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars, extra = keep[:], 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(keep, chars)}


# تقسيم Qwen الأولي: \p{L} حرف، و\p{N} رقم. وre في Python لا تعرفهما،
# فنكتب الحرف [^\W\d_] والرقم \d، وهما قريبان جدًا منهما
L_, N_ = r"[^\W\d_]", r"\d"
SPLIT = re.compile(
    rf"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?{L_}+|(?:_)?{L_}+|{N_}"
    rf"| ?[^\s\w]+[\r\n]*| ?_+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")


class QwenTokenizer:
    """مُجزِّئ الفصل الأول بالبايتات، بدمجات Qwen ومفرداته."""

    def __init__(self, folder=HERE):
        t = json.loads((folder / "tokenizer.json").read_text(encoding="utf-8"))
        self.vocab = t["model"]["vocab"]
        self.rank = {tuple(m): i for i, m in enumerate(t["model"]["merges"])}
        self.special = {a["content"]: a["id"] for a in t["added_tokens"]}
        self.inverse = {i: s for s, i in self.vocab.items()}
        self.inverse.update({i: s for s, i in self.special.items()})
        self.b2u = bytes_to_unicode()
        self.u2b = {c: b for b, c in self.b2u.items()}
        self.cache = {}

    def bpe(self, word):
        """أقل الأزواج رتبة يُدمج أولًا، حتى لا يبقى زوج في الدمجات."""
        if word in self.cache:
            return self.cache[word]
        parts = list(word)
        while len(parts) > 1:
            pairs = [(self.rank.get(p, math.inf), i)
                     for i, p in enumerate(zip(parts, parts[1:]))]
            r, i = min(pairs)
            if r == math.inf:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        ids = [self.vocab[p] for p in parts]
        self.cache[word] = ids
        return ids

    def encode(self, text):
        import unicodedata
        text = unicodedata.normalize("NFC", text)
        names = sorted(self.special, key=len, reverse=True)
        pieces = re.split("(" + "|".join(map(re.escape, names)) + ")", text)
        ids = []
        for piece in pieces:
            if piece in self.special:
                ids.append(self.special[piece])
                continue
            for word in SPLIT.findall(piece):
                ids += self.bpe("".join(self.b2u[b] for b in word.encode("utf-8")))
        return ids

    def decode(self, ids):
        text = "".join(self.inverse[i] for i in ids)
        return bytes(self.u2b[c] for c in text).decode("utf-8", "replace")


# ---------------------------------------------------------------- القياس والتوليد

def test_docs(lang, split="test"):
    """وثائق اختبار الويب من الفصل الثالث والعشرين، نصًا، بمُجزِّئنا نفسه."""
    merges = P.load_merges()
    stream = [int(t) for t in P.read(f"{lang}_{split}")]
    docs, cur = [], []
    for t in stream:
        if t == P.BOS:
            if cur:
                docs.append(cur)
            cur = []
        elif t != P.EOS:
            cur.append(t)
    if cur:
        docs.append(cur)
    return [P.decode(d, merges) for d in docs]


def text_bits(model, tok, docs, window=512):
    """بتات لكل بايت لنص كل وثيقة: سالب لوغاريتم احتمالها مقسومًا على بايتاتها."""
    nats = size = count = 0
    with torch.no_grad():
        for doc in docs:
            ids = tok.encode(doc)
            for a in range(0, len(ids) - 1, window):
                x = torch.tensor([ids[a:a + window]])
                y = torch.tensor([ids[a + 1:a + window + 1]])
                x = x[:, :y.shape[1]]
                logp = torch.log_softmax(model(x).double(), -1)
                nats -= logp.gather(-1, y.unsqueeze(-1)).sum().item()
                count += y.numel()
            size += len(doc.encode("utf-8")) - len(tok.decode(ids[:1]).encode("utf-8"))
    return nats / count, nats / math.log(2) / size, count / size


def chat(question):
    """قالب المحادثة في Qwen3، بلا تفكير: ما بين <think> و</think> فارغ."""
    return (f"<|im_start|>user\n{question}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n")


def generate(model, tok, prompt, n_new=40):
    """أعلى توكن في كل خطوة، حتى n_new توكنًا أو نهاية الرد."""
    ids = tok.encode(prompt)
    stop = {tok.special["<|im_end|>"], tok.special["<|endoftext|>"]}
    new = []
    with torch.no_grad():
        for _ in range(n_new):
            nxt = int(model(torch.tensor([ids + new]))[0, -1].argmax())
            if nxt in stop:
                break
            new.append(nxt)
    return tok.decode(new)


if __name__ == "__main__":
    download()
    model, tok = load(), QwenTokenizer()
    print(sum(p.numel() for p in model.parameters()))
    print(generate(model, tok, "The capital of France is", 12))
    print(generate(model, tok, chat("ما عاصمة فرنسا؟"), 30))
