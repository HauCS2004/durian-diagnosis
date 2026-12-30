"""Pipeline VLM -> truy xuất (C3: dense + reranker) -> LLM, chuyển từ notebook rag-c1-c4-test.
Cần GPU. Chạy được trên Kaggle (2 x T4), Modal hoặc máy có GPU khoảng 16 GB."""
import io
import json
import re
import time

import numpy as np
import torch
from PIL import Image, ImageOps

from . import config as C
from .prompts import SYSTEM, USER
from .text_utils import (build_context, build_query, citation_check, cited_ids, doc_text, official_first,
                         short_source, to_items, vlm_label_to_class)

CJK_RE = re.compile(r"[　-鿿가-힯＀-￯]")


def load_image(image_bytes):
    """Đọc ảnh, xoay theo EXIF, đưa về 400 x 400 như ảnh huấn luyện (cắt giữa nếu không vuông)."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    if img.size != (C.IMAGE_SIZE, C.IMAGE_SIZE):
        img = ImageOps.fit(img, (C.IMAGE_SIZE, C.IMAGE_SIZE))
    return img


def log(msg, t0):
    print(f"[pipeline] {msg} ({time.time() - t0:.0f} s)", flush=True)


class DurianPipeline:
    def __init__(self):
        t0 = time.time()
        n_gpu = torch.cuda.device_count()
        assert n_gpu > 0, "Cần GPU để chạy pipeline"
        self.dev_vlm = 0
        self.dev_llm = 1 if n_gpu > 1 else 0
        self.vlm_q = json.load(open(C.VLM_QUESTIONS_PATH, encoding="utf-8"))
        assert set(self.vlm_q) >= {"disease", "attributes", "description"}, \
            "data/vlm_questions.json phải có 3 khóa: disease, attributes, description"
        log("bắt đầu nạp, GPU: " + torch.cuda.get_device_name(0), t0)
        self._load_kb()
        log("xong kho tri thức + BGE-M3 + reranker", t0)
        self._load_vlm()
        log("xong VLM + adapter", t0)
        self._load_llm()
        log("xong LLM. SẴN SÀNG", t0)

    # ------------------------------------------------------------------ kho tri thức
    def _load_kb(self):
        from qdrant_client import QdrantClient, models
        from sentence_transformers import CrossEncoder, SentenceTransformer

        self.docs = json.load(open(C.KB_PATH, encoding="utf-8"))
        assert set(C.RAG_NAME.values()) == {d["disease"] for d in self.docs}, \
            "Tên bệnh trong RAG_v9.json không khớp bảng RAG_NAME trong config.py"
        self.models = models
        dev = f"cuda:{self.dev_vlm}"
        self.embedder = SentenceTransformer(C.EMB_NAME, device=dev)
        self.embedder.half()
        self.reranker = CrossEncoder(C.RERANK_NAME, device=dev, max_length=512)
        self.reranker.model.half()

        # 734 đoạn rất nhỏ: dựng Qdrant trong bộ nhớ mỗi lần khởi động, khỏi cần server riêng
        self.qdrant = QdrantClient(":memory:")
        self.collection = "durian"
        get_dim = getattr(self.embedder, "get_embedding_dimension", None) or self.embedder.get_sentence_embedding_dimension
        dim = get_dim()
        self.qdrant.create_collection(
            self.collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
        vecs = self.embedder.encode([doc_text(d) for d in self.docs], normalize_embeddings=True, batch_size=32)
        self.qdrant.upsert(self.collection, points=[
            models.PointStruct(id=i, vector=vecs[i].tolist(), payload=self.docs[i]) for i in range(len(self.docs))])

    def dense_search(self, query, disease_name, k):
        m = self.models
        qvec = self.embedder.encode([query], normalize_embeddings=True)[0].tolist()
        flt = None
        if C.USE_DISEASE_FILTER and disease_name:
            flt = m.Filter(must=[m.FieldCondition(key="disease", match=m.MatchValue(value=disease_name))])
        pts = self.qdrant.query_points(self.collection, query=qvec, limit=k, with_payload=True,
                                       query_filter=flt).points
        return [(p.payload, float(p.score)) for p in pts]

    def rerank(self, query, cands, k):
        if not cands:
            return []
        sc = self.reranker.predict([(query, doc_text(p)) for p, _ in cands], batch_size=16)
        return [(cands[i][0], float(sc[i])) for i in np.argsort(-sc)[:k]]

    def retrieve(self, query, disease_name, question):
        """Cấu hình C3: dense lấy 20 ứng viên -> reranker -> (ưu tiên nguồn chính thống) -> top 5."""
        ranked = self.rerank(query, self.dense_search(query, disease_name, C.N_CAND), k=C.N_CAND)
        if C.OFFICIAL_FIRST:
            ranked = official_first(ranked, question)
        return ranked[:C.TOP_K]

    # ------------------------------------------------------------------ VLM
    def _load_vlm(self):
        from peft import PeftModel
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

        self.bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            C.VLM_BASE, quantization_config=self.bnb, device_map={"": self.dev_vlm})
        self.vlm = PeftModel.from_pretrained(base, C.ADAPTER_PATH).eval()
        self.vlm_proc = AutoProcessor.from_pretrained(C.VLM_BASE)
        self.labels6 = list(C.CLASS_ID.keys())

    def _vlm(self, img, q, n):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}]
        text = self.vlm_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = self.vlm_proc(text=[text], images=[img], return_tensors="pt").to(f"cuda:{self.dev_vlm}")
        with torch.no_grad():
            out = self.vlm.generate(**inp, max_new_tokens=n, do_sample=False)
        return self.vlm_proc.batch_decode(out[:, inp.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()

    def _vlm_batch(self, img, questions, max_new_tokens):
        """Hỏi VLM nhiều câu về cùng một ảnh trong một lượt generate (đệm bên trái). Lỗi thì chạy lần lượt."""
        proc = self.vlm_proc
        texts = [proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}],
                                          tokenize=False, add_generation_prompt=True) for q in questions]
        old = proc.tokenizer.padding_side
        proc.tokenizer.padding_side = "left"
        try:
            inp = proc(text=texts, images=[img] * len(questions), return_tensors="pt", padding=True).to(f"cuda:{self.dev_vlm}")
            with torch.no_grad():
                out = self.vlm.generate(**inp, max_new_tokens=max(max_new_tokens), do_sample=False)
            n = inp.input_ids.shape[1]
            return [proc.batch_decode(out[i:i + 1, n:], skip_special_tokens=True)[0].strip() for i in range(len(questions))]
        except Exception as e:
            print(f"[pipeline] VLM batch lỗi ({type(e).__name__}), chuyển sang chạy lần lượt", flush=True)
            torch.cuda.empty_cache()
            return [self._vlm(img, q, n) for q, n in zip(questions, max_new_tokens)]
        finally:
            proc.tokenizer.padding_side = old

    def class_probs(self, img):
        """Độ tin cậy: cộng log-xác suất token của từng tên lớp, softmax qua 6 lớp (RQ4 trong bài)."""
        proc = self.vlm_proc
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.vlm_q["disease"]}]}]
        prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        old = proc.tokenizer.padding_side
        proc.tokenizer.padding_side = "right"
        try:
            inp = proc(text=[prompt + l + "<|im_end|>" for l in self.labels6], images=[img] * 6,
                       return_tensors="pt", padding=True).to(f"cuda:{self.dev_vlm}")
            plen = proc(text=[prompt], images=[img], return_tensors="pt").input_ids.shape[1]
            with torch.no_grad():
                lg = self.vlm(**inp).logits.float()
        finally:
            proc.tokenizer.padding_side = old
        lp = torch.log_softmax(lg[:, :-1], -1).gather(-1, inp.input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        lens = inp.attention_mask.sum(1)
        sc = torch.stack([lp[r, plen - 1:lens[r] - 1].sum() for r in range(6)])
        return torch.softmax(sc, 0).cpu().numpy()

    def analyze(self, image_bytes):
        """Ảnh -> nhãn, thuộc tính, mô tả, độ tin cậy và cảnh báo."""
        img = load_image(image_bytes)
        t0 = time.time()
        tasks = ("disease", "attributes", "description")
        label, attr_raw, desc = self._vlm_batch(img, [self.vlm_q[t] for t in tasks], [C.VLM_MAXTOK[t] for t in tasks])
        m = re.search(r"\{.*\}", attr_raw, flags=re.S)
        try:
            attrs = json.loads(m.group(0)) if m else {}
        except Exception:
            attrs = {}
        probs = self.class_probs(img)
        order = np.argsort(-probs)
        cls = vlm_label_to_class(label)
        idx_of = {cid: i for i, cid in enumerate(C.CLASS_ID.values())}
        if cls is None:                      # nhãn sinh ra không quy được về lớp nào -> lấy lớp có xác suất cao nhất
            cls = list(C.CLASS_ID.values())[int(order[0])]
        conf = float(probs[idx_of[cls]])     # độ tin cậy của chính nhãn VLM sinh ra (Thuật toán 3.2), không phải max
        return {
            "label": label,
            "class_id": cls,
            "disease_name": C.RAG_NAME.get(cls),
            "attributes": attrs,
            "description": desc,
            "confidence": round(conf, 4),
            "warning": conf < C.TAU,
            "top2": [{"label": self.labels6[i], "prob": round(float(probs[i]), 4)} for i in order[:2]],
            "vlm_sec": round(time.time() - t0, 2),
        }

    # ------------------------------------------------------------------ LLM
    def _load_llm(self):
        self.vllm = None
        if C.LLM_BACKEND == "vllm":
            from .llm_vllm import VLLMClient

            self.vllm = VLLMClient(C.VLLM_URL)
            self.vllm.wake()   # bật server sớm, không chờ
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

        self.llm_tok = AutoTokenizer.from_pretrained(C.LLM_NAME)
        self.llm = AutoModelForCausalLM.from_pretrained(
            C.LLM_NAME, quantization_config=self.bnb, device_map={"": self.dev_llm}).eval()

        # Chặn token chữ Hán / Nhật / Hàn / toàn khổ (prompt thôi là không đủ với Qwen)
        byte_dec = {v: k for k, v in bytes_to_unicode().items()}

        def is_cjk_token(tok):
            try:
                raw = bytes(byte_dec[ch] for ch in tok)
            except KeyError:
                return False
            return any(0xE3 <= x <= 0xED or x == 0xEF for x in raw)

        banned = torch.tensor([i for t, i in self.llm_tok.get_vocab().items() if is_cjk_token(t)], dtype=torch.long)

        class BanTokens(LogitsProcessor):
            def __call__(self, input_ids, scores):
                scores[:, banned.to(scores.device)] = -float("inf")
                return scores

        self.no_cjk = LogitsProcessorList([BanTokens()])
        self.stop_ids = [self.llm_tok.convert_tokens_to_ids("<|im_end|>"),
                         self.llm_tok.convert_tokens_to_ids("<|endoftext|>")]

    def _clean(self, ans):
        ans = re.split(r"<\|im_end\|>|<\|endoftext\|>|<\|im_start\|>", ans)[0]
        m = CJK_RE.search(ans)
        if m:
            ans = ans[:m.start()]
        return ans.strip()

    def _prompt(self, system, user):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self.llm_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def run_llm(self, system, user, max_new_tokens=C.LLM_MAX_NEW_TOKENS):
        if self.vllm:
            return self._clean(self.vllm.generate(system, [user], max_new_tokens)[0])
        inp = self.llm_tok(self._prompt(system, user), return_tensors="pt").to(f"cuda:{self.dev_llm}")
        with torch.no_grad():
            out = self.llm.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                    logits_processor=self.no_cjk, eos_token_id=self.stop_ids,
                                    pad_token_id=self.llm_tok.eos_token_id)
        return self._clean(self.llm_tok.decode(out[0, inp.input_ids.shape[1]:], skip_special_tokens=False))

    def run_llm_batch(self, system, users, max_new_tokens=C.SECTION_MAX_NEW_TOKENS):
        """Viết nhiều mục trong một lượt generate (đệm bên trái). Thiếu bộ nhớ GPU thì chạy lần lượt."""
        if self.vllm:
            return [self._clean(a) for a in self.vllm.generate(system, users, max_new_tokens)]
        tok = self.llm_tok
        old = tok.padding_side
        tok.padding_side = "left"
        try:
            inp = tok([self._prompt(system, u) for u in users], return_tensors="pt", padding=True).to(f"cuda:{self.dev_llm}")
        finally:
            tok.padding_side = old
        try:
            with torch.no_grad():
                out = self.llm.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False,
                                        logits_processor=self.no_cjk, eos_token_id=self.stop_ids,
                                        pad_token_id=tok.pad_token_id or tok.eos_token_id)
        except torch.cuda.OutOfMemoryError:
            del inp
            torch.cuda.empty_cache()
            print("[pipeline] hết bộ nhớ GPU khi chạy batch, chuyển sang chạy lần lượt", flush=True)
            return [self.run_llm(system, u, max_new_tokens) for u in users]
        n = inp.input_ids.shape[1]
        return [self._clean(tok.decode(out[i, n:], skip_special_tokens=False)) for i in range(len(users))]

    # ------------------------------------------------------------------ API công khai
    def _context(self, vlm):
        """Lấy thông tin nhận diện an toàn (không tin dữ liệu gửi từ trình duyệt)."""
        cls = vlm.get("class_id") if vlm.get("class_id") in C.RAG_NAME else None
        disease_name = C.RAG_NAME.get(cls)
        label = disease_name or str(vlm.get("label", ""))[:200]
        description = str(vlm.get("description", ""))[:1000]
        attrs = vlm.get("attributes") if isinstance(vlm.get("attributes"), dict) else {}
        return cls, disease_name, label, description, json.dumps(attrs, ensure_ascii=False)[:1000]

    def _user_prompt(self, label, attrs, description, hits, question):
        return USER.format(label=label, attrs=attrs, description=description,
                           context=build_context(hits), question=question)

    @staticmethod
    def _source(p):
        return {"id": p["id"], "section": p["section"], "source": short_source(p["source"]),
                "official": bool(p.get("nguon_chinh_thong")), "content": p["content"]}

    def ask(self, vlm, question):
        """Trả lời một câu hỏi, dùng lại kết quả VLM đã có (câu hỏi tiếp theo không chạy lại VLM)."""
        cls, disease_name, label, description, attrs = self._context(vlm)
        t0 = time.time()
        hits = self.retrieve(build_query(label, description, question), disease_name, question)
        ret_sec = time.time() - t0
        t1 = time.time()
        answer = self.run_llm(SYSTEM, self._user_prompt(label, attrs, description, hits, question))
        llm_sec = time.time() - t1
        return {
            "question": question,
            "answer": answer,
            "sources": [self._source(p) for p, _ in hits],
            **citation_check(answer, hits),
            "retrieval_sec": round(ret_sec, 3),
            "llm_sec": round(llm_sec, 2),
        }

    def report(self, vlm, question=""):
        """Báo cáo chẩn đoán đủ các mục: (trả lời câu hỏi), triệu chứng, nguyên nhân, điều trị, phòng ngừa."""
        cls, disease_name, label, description, attrs = self._context(vlm)
        plan = ([("tra_loi", question)] if question else []) + \
               (C.SECTIONS_HEALTHY if cls == "Leaf_Healthy" else C.SECTIONS_DISEASE)
        t0 = time.time()
        users, pool = [], {}
        for _, q in plan:
            hits = self.retrieve(build_query(label, description, q), disease_name, q)
            users.append(self._user_prompt(label, attrs, description, hits, q + C.SECTION_STYLE))
            for p, _ in hits:
                pool.setdefault(p["id"], p)
        ret_sec = time.time() - t0
        t1 = time.time()
        answers = self.run_llm_batch(SYSTEM, users)
        llm_sec = time.time() - t1
        ids = [i for i in cited_ids(answers) if i in pool] or list(pool)
        return {
            "question": question,
            "sections": {key: to_items(a) for (key, _), a in zip(plan, answers)},
            "citations": [self._source(pool[i]) for i in ids],
            "retrieval_sec": round(ret_sec, 3),
            "llm_sec": round(llm_sec, 2),
        }

    def warmup(self):
        return True

    def diagnose(self, image_bytes, question=""):
        t0 = time.time()
        vlm = self.analyze(image_bytes)
        rep = self.report(vlm, question)
        return {"vlm": vlm, **rep, "total_sec": round(time.time() - t0, 2)}
