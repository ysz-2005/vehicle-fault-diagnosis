# -*- coding: utf-8 -*-
"""可选的真实生成后端：Qwen2.5-0.5B-Instruct (4bit NF4) + RAFT adapter output_rag2。

设计要点：
  - 与训练/端到端评测完全同一套 prompt（pipeline.build 产出的 system/user），
    生成参数沿用 eval_e2e.py：贪心、max_new_tokens=160、repetition_penalty=1.05；
  - 后台异步加载，不阻塞检索服务启动；
  - 依赖或权重缺失（例如云端部署）时自动 disabled，服务降级为抽取式答案，
    绝不伪装成模型输出；
  - 线程安全：同一时刻只允许一次生成，避免 4GB 显存上并发 OOM。
"""
import importlib.util
import os
import threading
import time


class Generator:
    def __init__(self):
        self.status = "disabled"      # disabled | loading | ready | failed
        self.error = None
        self.detail = None
        self.tok = None
        self.model = None
        self._lock = threading.Lock()
        self._gen_lock = threading.Lock()

    # ------------------------------------------------------------------
    @staticmethod
    def _locate():
        """返回 (model_path, adapter_path)；找不到返回 (None, None)。"""
        here = os.path.dirname(os.path.abspath(__file__))
        cands = [
            os.environ.get("RAG_MODEL_PATH", ""),
            os.path.join(here, "models", "qwen--Qwen2.5-0.5B-Instruct", "snapshots", "master"),
            os.path.join(os.path.dirname(here), "auto_qa", "models", "models",
                         "qwen--Qwen2.5-0.5B-Instruct", "snapshots", "master"),
        ]
        model = next((p for p in cands if p and os.path.isfile(
            os.path.join(p, "model.safetensors"))), None)
        if not model:
            return None, None
        adapter = os.environ.get("RAG_ADAPTER", "")
        if not adapter:
            for p in (os.path.join(here, "adapters", "output_rag2"),
                      os.path.join(os.path.dirname(here), "auto_qa", "output_rag2")):
                if os.path.isfile(os.path.join(p, "adapter_model.safetensors")):
                    adapter = p
                    break
        if not adapter or not os.path.isfile(os.path.join(adapter, "adapter_model.safetensors")):
            return None, None
        return model, adapter

    def start(self, enabled=True):
        """探测并后台加载。缺依赖/缺权重时静默保持 disabled。"""
        if not enabled:
            return
        missing = [m for m in ("torch", "transformers", "peft", "bitsandbytes")
                   if importlib.util.find_spec(m) is None]
        if missing:
            self.detail = "缺少依赖: " + ", ".join(missing)
            return
        model, adapter = self._locate()
        if not model:
            self.detail = "未找到模型权重或 adapter"
            return
        self.status = "loading"
        self.detail = os.path.basename(adapter)
        threading.Thread(target=self._load, args=(model, adapter), daemon=True).start()

    def _load(self, model_path, adapter_path):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
            from peft import PeftModel

            t0 = time.time()
            tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            tok.padding_side = "left"
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16)
            m = AutoModelForCausalLM.from_pretrained(
                model_path, quantization_config=bnb,
                device_map={"": 0}, trust_remote_code=True)
            m = PeftModel.from_pretrained(m, adapter_path, adapter_name="rag")
            m.set_adapter("rag")
            m.eval()
            # 模型自带 generation_config 含 do_sample / temperature / top_p，
            # 与贪心解码冲突，这里显式统一为训练/评测口径。
            m.generation_config.do_sample = False
            m.generation_config.temperature = None
            m.generation_config.top_p = None
            m.generation_config.top_k = None
            m.generation_config.repetition_penalty = 1.05
            with self._lock:
                self.tok, self.model = tok, m
                self.status = "ready"
                self.error = None
            print(f"[gen] model ready in {time.time() - t0:.1f}s "
                  f"({os.path.basename(adapter_path)})", flush=True)
        except Exception as e:                                   # pragma: no cover
            with self._lock:
                self.status = "failed"
                self.error = f"{type(e).__name__}: {e}"
            print(f"[gen] load failed: {self.error}", flush=True)

    def wait(self, timeout=45.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = self.status
            if s in ("ready", "disabled", "failed"):
                return s
            time.sleep(0.2)
        return self.status

    # ------------------------------------------------------------------
    def generate(self, system, user, max_new_tokens=200):
        """返回模型答案；不可用/异常时返回 None，由调用方降级。"""
        if self.status != "ready" or self.model is None:
            return None
        import torch
        with self._gen_lock:
            try:
                text = self.tok.apply_chat_template(
                    [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
                    tokenize=False, add_generation_prompt=True)
                enc = self.tok([text], return_tensors="pt").to(self.model.device)
                with torch.no_grad():
                    out = self.model.generate(
                        **enc, max_new_tokens=max_new_tokens,
                        do_sample=False, repetition_penalty=1.05,
                        pad_token_id=self.tok.pad_token_id,
                        eos_token_id=self.tok.eos_token_id)
                cut = enc["input_ids"].shape[1]
                ans = self.tok.decode(out[0][cut:], skip_special_tokens=True).strip()
                return ans or None
            except Exception as e:                               # pragma: no cover
                print(f"[gen] generate failed: {type(e).__name__}: {e}", flush=True)
                return None
