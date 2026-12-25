"""CH36 — عامل استدلال منفرد، وطابور محدود، ومهلة على مستوى العملية."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import multiprocessing as mp
import queue
import threading
from time import monotonic
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from .serving_protocol import ServingRequest

# نقل داخلي محدود؛ لا نسمح بكائنات pickle من النموذج على قناة النتائج.
MAX_IPC_BYTES = 65_536
ERROR_MESSAGES = {
    "queue_full": "Serving queue is full.",
    "service_closed": "Serving supervisor is closed.",
    "startup_timeout": "Worker startup deadline exceeded.",
    "startup_failed": "Worker could not start.",
    "generation_timeout": "Generation deadline exceeded; worker stopped.",
    "worker_failed": "Worker or response failed.",
    "context_limit": "Prompt plus requested continuation exceeds model context.",
}


class WorkerRequestError(RuntimeError):
    """رفض متوقع لا يستدعي هدم العملية؛ نعيد رسالة ثابتة لا تفاصيل داخلية."""

    def __init__(self, code: str, message: str = ""):
        if code != "context_limit":
            raise ValueError("Unknown expected worker error")
        self.code = code
        super().__init__(message or ERROR_MESSAGES[code])


def _packet(obj: dict) -> bytes:
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")
    if len(data) > MAX_IPC_BYTES:
        raise ValueError("IPC message too large")
    return data


def _worker_main(conn, factory: Callable, factory_args: tuple) -> None:
    """عملية مملوكة للمشرف، تنشئ النموذج مرة ثم تنفذ طلبًا واحدًا كل مرة."""
    from .serving_protocol import parse_request

    try:
        try:
            backend = factory(*factory_args)
            if not callable(backend):
                raise TypeError("Backend must be callable")
        except Exception:
            conn.send_bytes(_packet({"kind": "startup_failed"}))
            return
        conn.send_bytes(_packet({"kind": "ready"}))
        while True:
            try:
                raw = conn.recv_bytes(MAX_IPC_BYTES)
            except (EOFError, OSError):
                return
            fatal = False
            try:
                request = parse_request(raw)
                result = backend(request)
                if type(result) is not dict:
                    raise TypeError("Backend must return a dict")
                response = _packet({"kind": "result", "result": result})
            except WorkerRequestError as exc:
                # لا نسرب رسالة الاستثناء أو prompt.
                response = _packet({"kind": "rejected", "code": exc.code})
            except Exception:
                response = _packet({"kind": "worker_failed"})
                fatal = True
            conn.send_bytes(response)
            if fatal:
                return
    except (EOFError, OSError):
        # قد يغلق المشرف القناة أو ينهي العامل؛ لا نطبع المدخل.
        return
    finally:
        conn.close()


@dataclass
class _Job:
    request: "ServingRequest"
    raw: bytes
    admitted: float
    done: threading.Event = field(default_factory=threading.Event)
    response: dict | None = None


def _timeout(value: float, label: str) -> float:
    if (type(value) not in (int, float) or not math.isfinite(value)
            or not 0 < value <= 300):
        raise ValueError(f"{label} must be finite and in (0, 300]")
    return float(value)


class ServingSupervisor:
    """مستقبل متزامن thread-safe؛ عملية spawn واحدة تحت سيطرة خيط جدولة واحد.

    max_pending هو عدد الطلبات المنتظرة، بالإضافة إلى طلب واحد قيد المعالجة
    في المجدول. المهلة الخاصة بالتوليد تبدأ بعد جاهزية العامل، لا عند القبول.
    """

    def __init__(self, factory: Callable, *, factory_args: tuple = (),
                 max_pending: int = 4, startup_timeout_s: float = 15.0,
                 generation_timeout_s: float = 2.0):
        if not callable(factory) or type(factory_args) is not tuple:
            raise ValueError("A callable factory and tuple arguments are required")
        if type(max_pending) is not int or not 1 <= max_pending <= 64:
            raise ValueError("max_pending must be an int in [1, 64]")
        self._factory, self._factory_args = factory, factory_args
        self._startup_timeout_s = _timeout(startup_timeout_s, "startup_timeout_s")
        self._generation_timeout_s = _timeout(generation_timeout_s, "generation_timeout_s")
        self._max_pending = max_pending
        self._ctx = mp.get_context("spawn")
        self._cond = threading.Condition()
        self._pending: deque[_Job] = deque()
        self._closed = False
        self._active = False
        # هذه المقابض ملك لخيط الجدولة؛ التطبيق لا يستخدمها مباشرة.
        self._process = None
        self._conn = None
        self._worker_pid: int | None = None
        self._dispatcher = threading.Thread(target=self._dispatch,
                                            name="ch36-dispatcher", daemon=True)
        self._dispatcher.start()

    def __enter__(self) -> "ServingSupervisor":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def snapshot(self) -> dict:
        """لقطة تشخيصية داخلية، لا تكشف أي نص من الطلبات."""
        with self._cond:
            return {"pending": len(self._pending), "active": self._active,
                    "closed": self._closed, "worker_pid": self._worker_pid}

    def _set_pid(self, pid: int | None) -> None:
        with self._cond:
            self._worker_pid = pid

    @staticmethod
    def _response(request: "ServingRequest", timing: dict, pid: int | None,
                  *, result: dict | None = None, error: str | None = None) -> dict:
        if (result is None) == (error is None):
            raise ValueError("Expected exactly one result/error")
        response = {"version": 1, "request_id": request.request_id,
                    "status": "ok" if error is None else "error",
                    "timing": timing, "worker_pid": pid}
        if error is None:
            response["result"] = result
        else:
            response["error"] = {"code": error, "message": ERROR_MESSAGES[error]}
        return response

    def _admission_error(self, request: "ServingRequest", code: str,
                         queue_s: float = 0.0) -> dict:
        return self._response(request, {"queue_s": queue_s, "startup_s": 0.0,
                                        "generation_s": 0.0}, None, error=code)

    def submit(self, request: "ServingRequest") -> dict:
        """يدخل طلبًا صحيحًا إلى طابور محدود أو يرفضه فورًا عند الامتلاء."""
        from .serving_protocol import ServingRequest, parse_request
        if type(request) is not ServingRequest:
            raise TypeError("submit expects a validated ServingRequest")
        # حتى المسار المحلي يمر بعقد JSON وحدود البروتوكول نفسه.
        raw = _packet(request.to_dict())
        parse_request(raw)
        with self._cond:
            if self._closed:
                return self._admission_error(request, "service_closed")
            if len(self._pending) >= self._max_pending:
                return self._admission_error(request, "queue_full")
            job = _Job(request, raw, monotonic())
            self._pending.append(job)
            self._cond.notify()
        # المجدول يعطي كل طلب مقبول نتيجة أو خطأ واحدًا، حتى أثناء الإغلاق.
        job.done.wait()
        assert job.response is not None
        return job.response

    def close(self) -> None:
        """ارفض المقبوض المنتظر والجديد؛ دع الفعّال يبلغ نتيجة أو مهلة ثم اجمع العامل."""
        with self._cond:
            self._closed = True
            self._reject_pending()
            self._cond.notify_all()
        self._dispatcher.join()
        if self._process is not None:
            raise RuntimeError("Worker could not be reaped")

    def _reject_pending(self) -> None:
        # يستدعى تحت القفل فقط.
        while self._pending:
            job = self._pending.popleft()
            job.response = self._admission_error(
                job.request, "service_closed", monotonic() - job.admitted)
            job.done.set()

    def _dispatch(self) -> None:
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._closed or self._pending)
                    if self._closed:
                        return
                    job = self._pending.popleft()
                    self._active = True
                try:
                    job.response = self._serve(job)
                except BaseException:
                    # لا نَدَع مستدعي submit معلقًا إذا عجز خيطنا عن المتابعة.
                    job.response = self._admission_error(
                        job.request, "worker_failed", monotonic() - job.admitted)
                    with self._cond:
                        self._closed = True
                        self._reject_pending()
                finally:
                    with self._cond:
                        self._active = False
                    job.done.set()
        finally:
            try:
                self._discard_worker(graceful=True)
            finally:
                with self._cond:
                    self._closed = True
                    self._active = False
                    self._reject_pending()

    def _discard_worker(self, *, graceful: bool = False) -> None:
        """إنهاء ثم join فعليًا، وتصعيد kill إذا لم يستجب العامل للإشارة."""
        process, conn = self._process, self._conn
        if process is None:
            return
        if graceful and conn is not None:
            # EOF يجعل حلقة العامل تخرج في غياب طلب جارٍ.
            conn.close()
        if graceful:
            process.join(0.25)
        if process.is_alive():
            process.terminate()
            process.join(0.5)
        if process.is_alive():
            process.kill()
            process.join(1.0)
        if process.is_alive():
            # لا ندّعي إنهاء عامل لم يجمعه النظام، ولا ننشئ عاملًا إضافيًا.
            raise RuntimeError("Worker still alive after terminate/kill")
        process.join()
        if conn is not None:
            conn.close()
        process.close()
        self._process, self._conn = None, None
        self._set_pid(None)

    def _exchange(self, raw: bytes | None, deadline: float) -> tuple[str, Any]:
        """خيط نقل محدود العمر يمنع recv/send الجزئي من تجاوز قرار المهلة.

        لا نكتفي بـ poll ثم recv لأن الرسالة قد لا تكون قد اكتملت بعد.
        إنهاء العملية وإغلاق الطرف الآخر يفك انتظار النقل قبل إعادة الاستخدام.
        """
        conn = self._conn
        assert conn is not None
        inbox: queue.Queue = queue.Queue(maxsize=1)

        def communicate():
            try:
                if raw is not None:
                    conn.send_bytes(raw)
                data = conn.recv_bytes(MAX_IPC_BYTES)
                inbox.put_nowait(("ok", json.loads(data.decode("utf-8"))))
            except Exception:
                inbox.put_nowait(("failed", None))

        listener = threading.Thread(target=communicate, name="ch36-ipc", daemon=True)
        listener.start()
        try:
            reply = inbox.get(timeout=max(0.0, deadline - monotonic()))
        except queue.Empty:
            reply = ("timeout", None)
        # حتى لو وصل الرد، لا نقبله إذا لم يصل المجدول إليه ضمن المهلة.
        if monotonic() > deadline:
            reply = ("timeout", None)
        if reply[0] == "timeout":
            self._discard_worker()
        listener.join(1.0)
        if listener.is_alive():
            self._discard_worker()
            listener.join(1.0)
            if listener.is_alive():
                raise RuntimeError("IPC thread did not exit")
            return "failed", None
        return reply

    def _ensure_worker(self) -> tuple[str | None, float, int | None]:
        if self._process is not None and self._process.is_alive():
            return None, 0.0, self._worker_pid
        self._discard_worker()
        start = monotonic()
        parent, child = self._ctx.Pipe(duplex=True)
        process = self._ctx.Process(target=_worker_main,
                                    args=(child, self._factory, self._factory_args),
                                    name="ch36-model-worker", daemon=True)
        try:
            process.start()
        except Exception:
            child.close()
            parent.close()
            process.close()
            return "startup_failed", monotonic() - start, None
        child.close()
        self._process, self._conn = process, parent
        pid = process.pid
        self._set_pid(pid)
        kind, packet = self._exchange(None, start + self._startup_timeout_s)
        if kind == "timeout":
            return "startup_timeout", monotonic() - start, pid
        if kind != "ok" or packet != {"kind": "ready"}:
            self._discard_worker()
            return "startup_failed", monotonic() - start, pid
        return None, monotonic() - start, pid

    def _serve(self, job: _Job) -> dict:
        timing = {"queue_s": monotonic() - job.admitted, "startup_s": 0.0,
                  "generation_s": 0.0}
        error, timing["startup_s"], pid = self._ensure_worker()
        if error:
            return self._response(job.request, timing, pid, error=error)
        start = monotonic()
        kind, packet = self._exchange(job.raw, start + self._generation_timeout_s)
        if kind == "timeout":
            error = "generation_timeout"
        elif kind != "ok" or type(packet) is not dict:
            error = "worker_failed"
            self._discard_worker()
        elif set(packet) == {"kind", "result"} and packet["kind"] == "result" and type(packet["result"]) is dict:
            from .serving_protocol import ProtocolError, encode_response
            timing["generation_s"] = monotonic() - start
            response = self._response(job.request, timing, pid, result=packet["result"])
            try:
                # غلاف الاستجابة أكبر من غلاف IPC؛ نقيد الرد النهائي أيضًا.
                encode_response(response)
                return response
            except ProtocolError:
                error = "worker_failed"
                self._discard_worker()
        elif packet == {"kind": "rejected", "code": "context_limit"}:
            error = "context_limit"
        else:
            error = "worker_failed"
            self._discard_worker()
        timing["generation_s"] = monotonic() - start
        return self._response(job.request, timing, pid, error=error)
