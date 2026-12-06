"""
Dedicated Hugging Face Transformers worker subprocess for baidu/Unlimited-SVG.
Runs inside .venv-svg-hf on 127.0.0.1 using verified Phase 1 mitigations:
  - Streaming direct-to-CUDA BF16 load (avoids 7.7 GiB WSL2 CPU RAM OOM)
  - Chunked SAM-ViT-B global attention (q_chunk_size=1024; fits 12 GB RTX 3060)
  - Streaming token output + StoppingCriteria cancellation
"""
from __future__ import annotations

import argparse
import gc
import json
import signal
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Optional

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

EOS_MARKER = "<\uff5cend\u2581of\u2581sentence\uff5c>"


class CancelStoppingCriteria(StoppingCriteria):
    def __init__(self, cancel_event: threading.Event) -> None:
        super().__init__()
        self._cancel_event = cancel_event

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        return self._cancel_event.is_set()


class CountingTextIteratorStreamer(TextIteratorStreamer):
    """TextIteratorStreamer that also tracks exact generated token count."""

    def __init__(self, tokenizer: Any, **kwargs: Any) -> None:
        super().__init__(tokenizer, **kwargs)
        self._saw_prompt = False
        self.generated_tokens = 0
        self._count_lock = threading.Lock()

    def put(self, value: Any) -> None:
        if not self._saw_prompt:
            self._saw_prompt = True
        else:
            try:
                n = int(value.numel())
            except Exception:
                n = 1
            with self._count_lock:
                self.generated_tokens += n
        super().put(value)

    def get_token_count(self) -> int:
        with self._count_lock:
            return self.generated_tokens


def patch_chunked_sam_attention(model: Any, q_chunk_size: int = 1024) -> int:
    """Replace SAM-ViT-B global Attention.forward to chunk attn_bias over query rows."""
    patched = 0
    for mod in model.modules():
        if mod.__class__.__name__ == "Attention" and hasattr(mod, "use_rel_pos") and hasattr(mod, "rel_pos_h"):
            mod_module = sys.modules[mod.__class__.__module__]
            add_decomposed_rel_pos = getattr(mod_module, "add_decomposed_rel_pos")

            def make_forward(m: Any) -> Any:
                def chunked_forward(x: torch.Tensor) -> torch.Tensor:
                    B, H, W, _ = x.shape
                    N = H * W
                    qkv = m.qkv(x).reshape(B, N, 3, m.num_heads, -1).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.reshape(3, B * m.num_heads, N, -1).unbind(0)

                    rel_h, rel_w = None, None
                    if m.use_rel_pos:
                        rel_h, rel_w = add_decomposed_rel_pos(q, m.rel_pos_h, m.rel_pos_w, (H, W), (H, W))

                    q = q.view(B, m.num_heads, N, -1)
                    k = k.view(B, m.num_heads, N, -1)
                    v = v.view(B, m.num_heads, N, -1)

                    if m.use_rel_pos:
                        rel_h = rel_h.view(B, m.num_heads, N, H, 1)
                        rel_w = rel_w.view(B, m.num_heads, N, 1, W)
                        if N <= q_chunk_size:
                            attn_bias = (rel_h + rel_w).view(B, m.num_heads, N, N)
                            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
                        else:
                            out = torch.empty_like(q)
                            for start in range(0, N, q_chunk_size):
                                end = min(start + q_chunk_size, N)
                                bias_chunk = (rel_h[:, :, start:end] + rel_w[:, :, start:end]).reshape(
                                    B, m.num_heads, end - start, N
                                )
                                out[:, :, start:end] = torch.nn.functional.scaled_dot_product_attention(
                                    q[:, :, start:end], k, v, attn_mask=bias_chunk
                                )
                                del bias_chunk
                        x_out = out
                    else:
                        x_out = torch.nn.functional.scaled_dot_product_attention(q, k, v)

                    x_out = x_out.view(B, m.num_heads, H, W, -1).permute(0, 2, 3, 1, 4).reshape(B, H, W, -1)
                    return m.proj(x_out)

                return chunked_forward

            mod.forward = make_forward(mod)
            patched += 1
    return patched


def load_model_streaming_cuda(model_path: str, weight_file: Path) -> Any:
    """Stream safetensors directly onto CUDA in BF16 using init_empty_weights."""
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config._attn_implementation = "eager"
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with init_empty_weights():
            model = AutoModel.from_config(config, trust_remote_code=True, attn_implementation="eager")
    finally:
        torch.set_default_dtype(prev_dtype)

    with safe_open(str(weight_file), framework="pt", device="cuda:0") as f:
        for k in f.keys():
            tensor = f.get_tensor(k)
            if tensor.is_floating_point():
                if tensor.dtype != torch.bfloat16:
                    tensor = tensor.to(torch.bfloat16)
                set_module_tensor_to_device(model, k, device="cuda:0", value=tensor, dtype=torch.bfloat16)
            else:
                set_module_tensor_to_device(model, k, device="cuda:0", value=tensor)

    for name, buf in list(model.named_buffers()):
        if buf.device.type == "meta":
            set_module_tensor_to_device(
                model, name, device="cuda:0", value=torch.zeros(buf.shape, dtype=buf.dtype, device="cuda:0")
            )
    for mod in model.modules():
        if hasattr(mod, "position_ids") and hasattr(mod, "num_positions") and mod.position_ids.device.type == "meta":
            mod.register_buffer("position_ids", torch.arange(mod.num_positions, device="cuda:0").expand((1, -1)))
    for mod in model.modules():
        if hasattr(mod, "_set_cos_sin_cache") and hasattr(mod, "inv_freq"):
            inv_freq = 1.0 / (mod.base ** (torch.arange(0, mod.dim, 2, device="cuda:0").float() / mod.dim))
            mod.register_buffer("inv_freq", inv_freq, persistent=False)
            mod._set_cos_sin_cache(seq_len=mod.max_position_embeddings, device="cuda:0", dtype=torch.bfloat16)

    return model.eval().cuda()


class WorkerState:
    def __init__(self, model_name: str, direct_cuda_load: bool, chunked_sam_attn: bool, sam_chunk_size: int) -> None:
        self.model_name = model_name
        self.direct_cuda_load = direct_cuda_load
        self.chunked_sam_attn = chunked_sam_attn
        self.sam_chunk_size = sam_chunk_size
        self.status = "loading"
        self.error: Optional[str] = None
        self.model: Any = None
        self.original_generate: Any = None
        self.tokenizer: Any = None
        self.gen_lock = threading.Lock()
        self.active_cancel_event: Optional[threading.Event] = None

    def load(self) -> None:
        try:
            print(f"[HF Worker] Locating {self.model_name}...", flush=True)
            model_path = snapshot_download(self.model_name)
            weights = sorted(Path(model_path).glob("model*.safetensors"))
            self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

            if self.direct_cuda_load and len(weights) == 1:
                print("[HF Worker] Loading via streaming direct-to-CUDA BF16 loader...", flush=True)
                self.model = load_model_streaming_cuda(model_path, weights[0])
            else:
                self.model = AutoModel.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    use_safetensors=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="eager",
                    low_cpu_mem_usage=True,
                ).eval().cuda()

            if self.chunked_sam_attn:
                patched = patch_chunked_sam_attention(self.model, q_chunk_size=self.sam_chunk_size)
                print(f"[HF Worker] Patched {patched} SAM global Attention layers (q_chunk_size={self.sam_chunk_size}).", flush=True)

            self.original_generate = self.model.generate
            self.status = "ready"
            print("[HF Worker] Ready.", flush=True)
        except Exception as exc:
            self.status = "error"
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()

    def request_cancel(self) -> bool:
        ev = self.active_cancel_event
        if ev is not None:
            ev.set()
            return True
        return False


def make_handler(state: WorkerState) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            sys.stdout.write("[HF Worker] " + (format % args) + "\n")
            sys.stdout.flush()

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": state.status, "error": state.error})
                return
            self._send_json(404, {"detail": "Not found"})

        def do_POST(self) -> None:
            if self.path == "/cancel":
                cancelled = state.request_cancel()
                self._send_json(200, {"ok": True, "signalled": cancelled})
                return

            if self.path != "/generate":
                self._send_json(404, {"detail": "Not found"})
                return

            if state.status != "ready":
                self._send_json(503, {"detail": f"Worker status is '{state.status}'", "error": state.error})
                return

            length = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"detail": f"Invalid JSON: {exc}"})
                return

            image_path = req.get("image_path")
            params = req.get("params") or {}
            if not image_path or not Path(image_path).is_file():
                self._send_json(400, {"detail": "Valid image_path is required"})
                return

            if not state.gen_lock.acquire(blocking=False):
                self._send_json(409, {"detail": "HF worker is already running a job"})
                return

            cancel_event = threading.Event()
            state.active_cancel_event = cancel_event
            state.status = "busy"

            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                def emit(obj: dict[str, Any]) -> None:
                    line = (json.dumps(obj, separators=(",", ":")) + "\n").encode("utf-8")
                    self.wfile.write(line)
                    self.wfile.flush()

                streamer = CountingTextIteratorStreamer(
                    state.tokenizer,
                    skip_prompt=True,
                    skip_special_tokens=True,
                    timeout=600.0,
                )
                stop_criteria = StoppingCriteriaList([CancelStoppingCriteria(cancel_event)])

                do_sample = bool(params.get("do_sample", False))
                temperature = float(params.get("temperature", 0.0))
                top_p = float(params.get("top_p", 1.0))
                top_k = int(params.get("top_k", 0))
                repetition_penalty = float(params.get("repetition_penalty", 1.0))
                max_new_tokens = int(params.get("max_new_tokens", 30000))

                gen_result: dict[str, Any] = {"error": None, "finish_reason": "stop"}

                def wrapped_generate(*args: Any, **kwargs: Any) -> Any:
                    kwargs.pop("temperature", None)
                    kwargs.pop("top_p", None)
                    kwargs.pop("top_k", None)
                    kwargs["max_new_tokens"] = max_new_tokens
                    kwargs["no_repeat_ngram_size"] = 0
                    kwargs["repetition_penalty"] = repetition_penalty
                    kwargs["streamer"] = streamer
                    kwargs["stopping_criteria"] = stop_criteria

                    if do_sample and temperature > 0.0:
                        kwargs["do_sample"] = True
                        kwargs["temperature"] = temperature
                        kwargs["top_p"] = top_p
                        if top_k > 0:
                            kwargs["top_k"] = top_k
                    else:
                        kwargs["do_sample"] = False

                    out = state.original_generate(*args, **kwargs)
                    in_len = args[0].shape[1] if args and hasattr(args[0], "shape") else None
                    out_len = out.shape[1] if hasattr(out, "shape") else None
                    if cancel_event.is_set():
                        gen_result["finish_reason"] = "cancelled"
                    elif in_len is not None and out_len is not None:
                        produced = out_len - in_len
                        eos_id = getattr(state.tokenizer, "eos_token_id", None)
                        last_tok = int(out[0, -1].item()) if out_len > 0 else None
                        if produced >= max_new_tokens and (eos_id is None or last_tok != eos_id):
                            gen_result["finish_reason"] = "length"
                        else:
                            gen_result["finish_reason"] = "stop"
                    return out

                def run_infer() -> None:
                    try:
                        state.model.generate = wrapped_generate
                        with TemporaryDirectory() as tmp_dir:
                            with torch.inference_mode():
                                state.model.infer(
                                    state.tokenizer,
                                    prompt="<image> SVG:",
                                    image_file=str(image_path),
                                    output_path=tmp_dir,
                                    base_size=2048,
                                    image_size=2048,
                                    crop_mode=False,
                                    eval_mode=True,
                                )
                    except torch.cuda.OutOfMemoryError as exc:
                        gen_result["error"] = f"CUDA Out of Memory: {exc}"
                        streamer.end()
                    except Exception as exc:
                        gen_result["error"] = f"{type(exc).__name__}: {exc}"
                        traceback.print_exc()
                        streamer.end()
                    finally:
                        state.model.generate = state.original_generate

                worker_thread = threading.Thread(target=run_infer, daemon=True)
                worker_thread.start()

                prev_tokens = 0
                try:
                    for text_piece in streamer:
                        if EOS_MARKER in text_piece:
                            text_piece = text_piece.replace(EOS_MARKER, "")
                        cur_tokens = streamer.get_token_count()
                        tok_delta = max(0, cur_tokens - prev_tokens)
                        prev_tokens = cur_tokens
                        if text_piece or tok_delta > 0:
                            emit({
                                "type": "chunk",
                                "text": text_piece,
                                "token_delta": tok_delta,
                                "total_tokens": cur_tokens,
                            })
                except BrokenPipeError:
                    cancel_event.set()
                finally:
                    worker_thread.join(timeout=30.0)

                if gen_result["error"]:
                    try:
                        emit({"type": "error", "message": gen_result["error"]})
                    except BrokenPipeError:
                        pass
                else:
                    finish_reason = "cancelled" if cancel_event.is_set() else gen_result["finish_reason"]
                    try:
                        emit({
                            "type": "done",
                            "finish_reason": finish_reason,
                            "total_tokens": streamer.get_token_count(),
                        })
                    except BrokenPipeError:
                        pass
            finally:
                state.active_cancel_event = None
                state.status = "ready"
                try:
                    torch.cuda.empty_cache()
                    gc.collect()
                except Exception:
                    pass
                state.gen_lock.release()

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10001)
    parser.add_argument("--model-name", default="baidu/Unlimited-SVG")
    parser.add_argument("--direct-cuda-load", action="store_true", default=True)
    parser.add_argument("--chunked-sam-attn", action="store_true", default=True)
    parser.add_argument("--sam-chunk-size", type=int, default=1024)
    args = parser.parse_args()

    state = WorkerState(
        model_name=args.model_name,
        direct_cuda_load=args.direct_cuda_load,
        chunked_sam_attn=args.chunked_sam_attn,
        sam_chunk_size=args.sam_chunk_size,
    )
    loader_thread = threading.Thread(target=state.load, daemon=True)
    loader_thread.start()

    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))

    def _shutdown_signal(signum: int, _frame: Any) -> None:
        print(f"[HF Worker] Received signal {signum}, shutting down...", flush=True)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _shutdown_signal)
    signal.signal(signal.SIGINT, _shutdown_signal)

    print(f"[HF Worker] Listening on http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
