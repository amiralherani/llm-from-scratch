"""التدريب الموزّع من الفصل الثاني والأربعين، كما كُتب في المتن.

    python distributed.py       # من مجلد lab/chapters/ch42: تجارب الفصل كلها

عمليات Python منفصلة على الجهاز نفسه، تتبادل الأعداد بمكتبة gloo من
torch.distributed. فلا يحتاج إلى بطاقة رسوميات، ويعمل على Windows وLinux وmacOS.
"""
import math
import os
import socket
import sys
import tempfile
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

CH = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CH / "ch22"), str(CH / "ch23")]
import pretrain as P  # noqa: E402

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")   # طرفية Windows

SEED, STEPS = 2026, 30
IGNORE = -100              # الهدف الذي لا نحسب خسارته، من الفصل 18


# ---------------------------------------------------------------- التشغيل

def _entry(rank, world, init, out, fn, args):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=init, rank=rank,
                            world_size=world)
    result = fn(rank, world, *args)
    torch.save(result, Path(out) / f"{rank}.pt")
    dist.barrier()          # لا نغلق المجموعة بأنفسنا: تُغلق حين تنتهي العملية


def free_port():
    """منفذ TCP غير مستعمل على هذا الجهاز، تلتقي عنده العمليات أول مرة."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(fn, world, *args):
    """يشغّل fn(rank, world, *args) في world عملية، ويعيد ما أعادته كل عملية."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        init = f"tcp://127.0.0.1:{free_port()}?use_libuv=0"  # torch على Windows يُبنى بلا libuv
        os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")  # تنبيهات الشبكة
        mp.spawn(_entry, args=(world, init, tmp, fn, args), nprocs=world,
                 join=True)
        return [torch.load(Path(tmp) / f"{r}.pt", weights_only=False)
                for r in range(world)]


def hello(rank, world):
    """كل عملية تعرف رقمها وعدد العمليات، ثم تجمع الأرقام كلها."""
    t = torch.tensor([float(rank)])
    dist.all_reduce(t)
    return rank, world, t.item()


# ---------------------------------------------------------------- الجمع الحلقي

def ring_all_reduce(t):
    """يجمع t من الجميع في كل عملية: نرسل يمينًا ونستقبل يسارًا."""
    r, w = dist.get_rank(), dist.get_world_size()
    chunks = list(t.view(-1).chunk(w))
    right, left = (r + 1) % w, (r - 1) % w
    for s in range(w - 1):                      # الجمع المبعثر
        send, recv = (r - s) % w, (r - s - 1) % w
        buf = torch.empty_like(chunks[recv])
        req = dist.isend(chunks[send].clone(), right)
        dist.recv(buf, left)
        req.wait()
        chunks[recv] += buf
    for s in range(w - 1):                      # التوزيع على الجميع
        send, recv = (r - s + 1) % w, (r - s) % w
        buf = torch.empty_like(chunks[recv])
        req = dist.isend(chunks[send].clone(), right)
        dist.recv(buf, left)
        req.wait()
        chunks[recv].copy_(buf)
    return t


def compare_ring(rank, world, n, integers):
    """جمعنا الحلقي مقابل all_reduce من المكتبة، على الأعداد نفسها."""
    g = torch.Generator().manual_seed(SEED + rank)
    x = (torch.randint(-1000, 1000, (n,), generator=g).float() if integers
         else torch.randn(n, generator=g))
    ours, theirs = ring_all_reduce(x.clone()), x.clone()
    dist.all_reduce(theirs)
    return (ours - theirs).abs().max().item()


def bandwidth(rank, world, sizes, repeat=20):
    """ملّي ثوانٍ لكل all_reduce بكل حجم: متوسط repeat مرات متتالية."""
    out = {}
    for n in sizes:
        x = torch.ones(n)
        dist.all_reduce(x)                      # مرة للتسخين لا نعدّها
        dist.barrier()
        t0 = time.perf_counter()
        for _ in range(repeat):
            dist.all_reduce(x)
        out[n] = (time.perf_counter() - t0) / repeat * 1000
    return out


# ---------------------------------------------------------------- التدريب

def model_and_batches(seed=SEED):
    torch.manual_seed(seed)
    model = P.use_doc(P.build(P.CFG, seed))
    batches = P.chunk_batches(P.read("train"), P.T, P.BATCH, seed=seed + 1,
                              shift=True)
    return model, batches


def flat(model, grad=False):
    return torch.cat([(p.grad if grad else p).detach().reshape(-1)
                      for p in model.parameters()])


def train_single(steps=STEPS, threads=None):
    """المرجع: عملية واحدة، والدفعة كلها."""
    if threads:
        torch.set_num_threads(threads)
    model, batches = model_and_batches()
    opt = P.AdamW(model.parameters(), lr=P.LR)
    first = None
    t0 = time.perf_counter()
    for _, (x, y) in zip(range(steps), batches):
        s, n = P.bigram.nll(model(x), y)
        opt.zero_grad()
        (s / n).backward()
        first = flat(model, grad=True) if first is None else first
        opt.step()
    return {"weights": flat(model), "grad": first,
            "seconds": time.perf_counter() - t0}


def my_share(x, y, rank, world):
    """صفوف هذه العملية من الدفعة: قطعة متصلة، بالترتيب."""
    return x.chunk(world)[rank], y.chunk(world)[rank]


def local_loss(model, x, y):
    """مجموع خسارة صفوفنا، مقسومًا على عدد التوكنات في الدفعة كلها."""
    s, n = P.bigram.nll(model(x), y)
    count = torch.tensor([float(n)])
    dist.all_reduce(count)
    return s / count


def sync_start(model):
    """الأوزان الأولى من العملية 0 إلى الجميع."""
    for p in model.parameters():
        dist.broadcast(p.data, src=0)


def sum_grads(model, how="each"):
    """مجموع التدرّجات من كل العمليات، في كل عملية."""
    params = list(model.parameters())
    if how == "bucket":                         # رسالة واحدة لكل التدرّجات
        g = flat(model, grad=True)
        dist.all_reduce(g)
        i = 0
        for p in params:
            p.grad.copy_(g[i:i + p.numel()].view_as(p))
            i += p.numel()
        return
    for p in params:                            # رسالة لكل مصفوفة
        ring_all_reduce(p.grad) if how == "ring" else dist.all_reduce(p.grad)


def train_dp(rank, world, steps=STEPS, how="each"):
    """تدريب البيانات المتوازية بأيدينا: كل عملية جزء من الدفعة."""
    model, batches = model_and_batches()
    sync_start(model)
    opt = P.AdamW(model.parameters(), lr=P.LR)
    talk, first = 0.0, None
    t0 = time.perf_counter()
    for _, (x, y) in zip(range(steps), batches):
        x, y = my_share(x, y, rank, world)
        opt.zero_grad()
        local_loss(model, x, y).backward()
        t1 = time.perf_counter()
        sum_grads(model, how)
        talk += time.perf_counter() - t1
        first = flat(model, grad=True) if first is None else first
        opt.step()
    return {"weights": flat(model), "grad": first,
            "seconds": time.perf_counter() - t0, "talk": talk}


class ShardedAdamW:
    """ZeRO 1: كل عملية تحفظ حالة AdamW لنصيبها من المَعلَمات."""

    def __init__(self, params, lr):
        self.params = list(params)
        self.rank, world = dist.get_rank(), dist.get_world_size()
        self.owner, load = [], [0] * world
        for p in sorted(self.params, key=lambda p: -p.numel()):
            r = load.index(min(load))           # الأقل حملًا يأخذ الأكبر
            load[r] += p.numel()
            self.owner.append((p, r))
        mine = [p for p, r in self.owner if r == self.rank]
        self.inner = P.AdamW(mine, lr=lr)
        self.load = load

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    @torch.no_grad()
    def step(self):
        for p, r in self.owner:                 # التدرّج إلى مالكه وحده
            dist.reduce(p.grad, dst=r)
        self.inner.step()
        for p, r in self.owner:                 # الوزن من مالكه إلى الجميع
            dist.broadcast(p.data, src=r)

    def state_numbers(self):
        return sum(m.numel() + v.numel()
                   for m, v in zip(self.inner.m, self.inner.v))


def train_zero(rank, world, steps=STEPS):
    model, batches = model_and_batches()
    sync_start(model)
    opt = ShardedAdamW(model.parameters(), lr=P.LR)
    for _, (x, y) in zip(range(steps), batches):
        x, y = my_share(x, y, rank, world)
        opt.zero_grad()
        local_loss(model, x, y).backward()
        opt.step()
    return {"weights": flat(model), "state": opt.state_numbers(),
            "load": opt.load}


def train_ddp(rank, world, steps=STEPS, global_mean=True):
    """للتحقق فقط: DistributedDataParallel من PyTorch، بالبيانات نفسها.

    DDP يأخذ متوسط التدرّجات بين العمليات. فإن أعطيناه متوسط خسارة كل عملية
    وحدها، صار التدرّج متوسط المتوسطات. وبـglobal_mean نعطيه ما يعيد المتوسط
    على الدفعة كلها: خسارتنا مضروبة في عدد العمليات.
    """
    from torch.nn.parallel import DistributedDataParallel as DDP
    model, batches = model_and_batches()
    ddp = DDP(model)
    opt = P.AdamW(model.parameters(), lr=P.LR)
    first = None
    for _, (x, y) in zip(range(steps), batches):
        x, y = my_share(x, y, rank, world)
        opt.zero_grad()
        if global_mean:
            loss = local_loss(ddp, x, y) * world
        else:
            s, n = P.bigram.nll(ddp(x), y)
            loss = s / n
        loss.backward()
        first = flat(model, grad=True) if first is None else first
        opt.step()
    return {"weights": flat(model), "grad": first}


def counts(steps=STEPS, world=2):
    """في كم خطوة اختلف عدد التوكنات المحسوبة بين أجزاء الدفعة؟"""
    _, batches = model_and_batches()
    differ = 0
    for _, (x, y) in zip(range(steps), batches):
        n = [int((part != IGNORE).sum()) for part in y.chunk(world)]
        differ += len(set(n)) > 1
    return differ


# ---------------------------------------------------------------- قسمة الطبقة

def split_ffn(rank, world):
    """الشبكة الأمامية مقسومة على العمليات: صفوف gate وup، وأعمدة down."""
    model, _ = model_and_batches()
    ffn = model.blocks[0].ffn
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4, P.T, P.CFG["d"], generator=g)
    with torch.no_grad():
        whole = ffn(x)
        gate = ffn.gate.weight.chunk(world, dim=0)[rank]   # f/world صفًا
        up = ffn.up.weight.chunk(world, dim=0)[rank]
        down = ffn.down.weight.chunk(world, dim=1)[rank]   # f/world عمودًا
        h = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
        out = h @ down.T                        # جزء من الناتج
        dist.all_reduce(out)                    # مجموع الأجزاء: الناتج كله
    return {"diff": (out - whole).abs().max().item(),
            "share": gate.numel() + up.numel() + down.numel(),
            "whole": sum(p.numel() for p in ffn.parameters())}


def same(a, b, what="weights"):
    """أكبر فرق بين نتيجتين، في الأوزان أو في تدرّج الخطوة الأولى."""
    return (a[what] - b[what]).abs().max().item()


def check():
    """فحص سريع لـlab_check.py: عمليتان، والجمع الحلقي، وقسمة الطبقة."""
    assert launch(hello, 2) == [(0, 2, 1.0), (1, 2, 1.0)]
    assert launch(compare_ring, 2, 101, True) == [0.0, 0.0]
    split = launch(split_ffn, 2)[0]
    assert split["diff"] < 1e-6 and 2 * split["share"] == split["whole"]


if __name__ == "__main__" and "--check" in sys.argv:
    check()
elif __name__ == "__main__":
    print(launch(hello, 4))
    print("ring:", launch(compare_ring, 4, 1000, True)[0],
          launch(compare_ring, 4, 1000, False)[0])
    single = train_single(threads=2)
    dp = launch(train_dp, 2)
    ring = launch(train_dp, 2, STEPS, "ring")
    bucket = launch(train_dp, 2, STEPS, "bucket")
    zero = launch(train_zero, 2)
    ddp = launch(train_ddp, 2)
    naive = launch(train_ddp, 2, STEPS, False)
    print("dp vs single:", same(dp[0], single), "ranks:", same(dp[0], dp[1]))
    print("ring vs dp:", same(ring[0], dp[0]))
    print("zero vs dp:", same(zero[0], dp[0]), [z["state"] for z in zero])
    print("ddp vs dp:", same(ddp[0], dp[0]), "naive:", same(naive[0], dp[0]),
          "steps with unequal counts:", counts())
    print("bucket vs dp:", same(bucket[0], dp[0]))
    print("seconds:", round(single["seconds"], 2),
          [(round(r[0]["seconds"], 2), round(r[0]["talk"], 2))
           for r in (dp, bucket)])
    print(launch(bandwidth, 2, [10 ** k for k in range(3, 8)])[0])
    print(launch(split_ffn, 2)[0])
