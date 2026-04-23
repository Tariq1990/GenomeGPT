import os
import json
import re
import urllib.request
import urllib.parse
from typing import Any, Dict, List, Tuple


class LocalRAGService:
    """
    Local retrieval service backed by persisted Chroma index.
    Uses HuggingFace embeddings and returns citation-aware insight text.
    """

    def __init__(
        self,
        persist_dir: str = "data/research_proposal/chroma",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        k: int = 4,
    ):
        self.persist_dir = persist_dir
        self.embedding_model = embedding_model
        self.k = k
        self.db = None
        self.error = None
        self._initialize()

    def _initialize(self) -> None:
        if not os.path.exists(self.persist_dir):
            self.error = f"RAG index not found at: {self.persist_dir}"
            return

        try:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except Exception:
                from langchain_community.embeddings import HuggingFaceEmbeddings

            try:
                from langchain_chroma import Chroma
            except Exception:
                from langchain_community.vectorstores import Chroma

            embeddings = HuggingFaceEmbeddings(model_name=self.embedding_model)
            self.db = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=embeddings,
            )
            self.error = None
        except Exception as e:
            self.error = str(e)
            self.db = None

    def is_ready(self) -> bool:
        return self.db is not None

    def _query(self, question: str, k: int) -> List[Tuple[Any, float]]:
        if not self.db:
            return []
        if hasattr(self.db, "similarity_search_with_relevance_scores"):
            return self.db.similarity_search_with_relevance_scores(question, k=k)
        if hasattr(self.db, "similarity_search_with_score"):
            return self.db.similarity_search_with_score(question, k=k)
        docs = self.db.similarity_search(question, k=k)
        return [(d, 0.0) for d in docs]

    @staticmethod
    def _format_sources(results: List[Tuple[Any, float]]) -> List[dict]:
        out = []
        for i, (doc, score) in enumerate(results, start=1):
            out.append(
                {
                    "idx": i,
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", "n/a"),
                    "score": round(float(score), 4),
                    "snippet": (doc.page_content or "").strip().replace("\n", " ")[:350],
                }
            )
        return out

    @staticmethod
    def _build_context(results: List[Tuple[Any, float]], max_chars: int = 900) -> str:
        parts = []
        for i, (doc, score) in enumerate(results, start=1):
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "n/a")
            text = (doc.page_content or "").strip().replace("\n", " ")
            parts.append(f"[{i}] source={src} page={page} score={score:.4f}\n{text[:max_chars]}")
        return "\n\n".join(parts)

    @staticmethod
    def _build_history_context(chat_history: List[Dict[str, Any]], max_turns: int = 6) -> str:
        if not chat_history:
            return ""
        tail = chat_history[-max_turns:]
        lines: List[str] = []
        for msg in tail:
            role = str(msg.get("role", "user")).lower()
            if role not in {"user", "assistant"}:
                continue
            content = str(msg.get("content", "")).strip().replace("\n", " ")
            if not content:
                continue
            lines.append(f"{role}: {content[:500]}")
        return "\n".join(lines)

    @staticmethod
    def _compose_retrieval_query(question: str, chat_history: List[Dict[str, Any]]) -> str:
        if not chat_history:
            return question
        recent_user = []
        for msg in reversed(chat_history):
            if str(msg.get("role", "")).lower() == "user":
                q = str(msg.get("content", "")).strip()
                if q:
                    recent_user.append(q)
            if len(recent_user) >= 2:
                break
        if not recent_user:
            return question
        recent_user.reverse()
        return " | ".join(recent_user + [question])

    @staticmethod
    def _risk_band(score: float) -> str:
        if score > 0.6:
            return "HIGH"
        if score >= 0.3:
            return "MODERATE"
        return "LOW"

    @staticmethod
    def _to_gene_list(high_impact_snps: List[str]) -> List[str]:
        genes: List[str] = []
        for snp in high_impact_snps:
            if "(" in snp and ")" in snp:
                gene = snp.split("(", 1)[1].split(")", 1)[0].strip()
                if gene:
                    genes.append(gene)
        return genes

    @staticmethod
    def _extractive_summary(results: List[Tuple[Any, float]], query: str) -> str:
        query_terms = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
        ranked: List[Tuple[int, str, int]] = []

        for i, (doc, _score) in enumerate(results, start=1):
            text = (doc.page_content or "").strip()
            sentences = re.split(r"(?<=[.!?])\s+", text)
            for s in sentences[:20]:
                s = s.strip().replace("\n", " ")
                if len(s) < 80:
                    continue
                terms = set(re.findall(r"[a-zA-Z0-9]+", s.lower()))
                overlap = len(query_terms.intersection(terms))
                if overlap > 0:
                    ranked.append((overlap, s, i))

        ranked.sort(key=lambda x: x[0], reverse=True)
        if not ranked:
            return "Retrieved literature did not contain high-confidence matching passages."
        top = ranked[:4]
        return " ".join([f"{sent} [{idx}]" for _, sent, idx in top])

    def generate_insight(
        self,
        final_risk_score: float,
        current_bmi: float,
        high_impact_snps: List[str],
    ) -> str:
        if not self.db:
            return (
                "RAG index is unavailable. "
                f"Reason: {self.error or 'unknown'}"
            )

        genes = self._to_gene_list(high_impact_snps)
        gene_part = ", ".join(genes) if genes else "type 2 diabetes genetics"
        query = (
            f"evidence for {gene_part}, polygenic risk, and clinical interpretation "
            f"with BMI {current_bmi}"
        )

        results = self._query(query, k=self.k)
        if not results:
            return "No relevant RAG documents were retrieved from the local index."

        summary = self._extractive_summary(results, query)
        risk = self._risk_band(final_risk_score)

        sources = []
        for i, (doc, score) in enumerate(results, start=1):
            src = doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "n/a")
            sources.append(f"[{i}] {src} (page {page}, score={score:.3f})")

        return (
            "*** GENERATED CLINICAL REPORT (RAG-Indexed) ***\n"
            "--------------------------------------------------\n"
            f"DIAGNOSIS POTENTIAL: {risk} Risk (Score: {final_risk_score:.3f})\n\n"
            f"GENOMIC ANALYSIS: {', '.join(high_impact_snps) if high_impact_snps else 'No high-impact SNPs detected'}\n"
            f"CLINICAL CONTEXT: BMI={current_bmi}\n\n"
            "LITERATURE-ALIGNED INTERPRETATION:\n"
            f"{summary}\n\n"
            "SOURCES:\n"
            + "\n".join(sources)
            + "\n--------------------------------------------------"
        )

    @staticmethod
    def _ollama_generate(
        question: str,
        context: str,
        history_context: str,
        model: str,
        style: str,
        url: str,
        timeout_seconds: int,
        num_predict: int,
        num_ctx: int,
    ) -> str:
        if style == "thesis":
            system_msg = (
                "You are a PhD research assistant. Use only provided context. "
                "Write sections: Key Findings, Interpretation, Limitations. "
                "Add citations like [1], [2]. Do not invent facts."
            )
        else:
            system_msg = (
                "You are a research assistant. Use only provided context. "
                "Keep answer concise and cite chunk numbers like [1], [2]."
            )

        user_msg = (
            f"Question:\n{question}\n\n"
            f"Recent chat context:\n{history_context or '(none)'}\n\n"
            f"Context chunks:\n{context}\n\n"
            "Write the answer with citations."
        )
        payload = {
            "model": model,
            "stream": False,
            "options": {
                "num_predict": num_predict,
                "num_ctx": num_ctx,
                "temperature": 0.2,
            },
            "messages": [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
        }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))
        return body.get("message", {}).get("content", "").strip()

    @staticmethod
    def _gemini_generate(
        question: str,
        context: str,
        history_context: str,
        model: str,
        style: str,
        api_key: str,
        timeout_seconds: int,
    ) -> str:
        if not api_key:
            raise RuntimeError("Gemini API key missing. Set GEMINI_API_KEY or pass gemini_api_key.")

        if style == "thesis":
            system_msg = (
                "You are a PhD research assistant. Use only provided context. "
                "Write sections: Key Findings, Interpretation, Limitations. "
                "Add citations like [1], [2]. Do not invent facts."
            )
        else:
            system_msg = (
                "You are a research assistant. Use only provided context. "
                "Keep answer concise and cite chunk numbers like [1], [2]."
            )

        prompt = (
            f"{system_msg}\n\n"
            f"Question:\n{question}\n\n"
            f"Recent chat context:\n{history_context or '(none)'}\n\n"
            f"Context chunks:\n{context}\n\n"
            "Write the answer with citations."
        )

        endpoint = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{urllib.parse.quote(model, safe='')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
            },
        }

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            body = json.loads(resp.read().decode("utf-8", errors="replace"))

        candidates = body.get("candidates", [])
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {body}")
        parts = candidates[0].get("content", {}).get("parts", [])
        text = "\n".join([p.get("text", "") for p in parts if p.get("text")]).strip()
        if not text:
            raise RuntimeError(f"Gemini returned empty text: {body}")
        return text

    def answer_question(
        self,
        question: str,
        k: int = 3,
        mode: str = "ollama",
        style: str = "thesis",
        ollama_model: str = "llama3.2:1b",
        ollama_url: str = "http://127.0.0.1:11434/api/chat",
        ollama_timeout_seconds: int = 900,
        ollama_num_predict: int = 220,
        ollama_num_ctx: int = 1024,
        gemini_model: str = "gemini-2.5-flash",
        gemini_api_key: str = "",
        gemini_timeout_seconds: int = 120,
        max_context_chars: int = 900,
        chat_history: List[Dict[str, Any]] | None = None,
    ) -> dict:
        if not self.db:
            return {
                "status": "error",
                "answer": f"RAG index unavailable: {self.error or 'unknown'}",
                "sources": [],
                "mode_used": "none",
            }

        chat_history = chat_history or []
        retrieval_query = self._compose_retrieval_query(question, chat_history)
        results = self._query(retrieval_query, k=k)
        if not results:
            return {
                "status": "error",
                "answer": "No relevant chunks found in local RAG index.",
                "sources": [],
                "mode_used": "none",
            }

        sources = self._format_sources(results)
        context = self._build_context(results, max_chars=max_context_chars)
        history_context = self._build_history_context(chat_history, max_turns=6)

        if mode == "extractive":
            return {
                "status": "success",
                "answer": self._extractive_summary(results, question),
                "sources": sources,
                "mode_used": "extractive",
            }

        if mode == "gemini":
            try:
                answer = self._gemini_generate(
                    question=question,
                    context=context,
                    history_context=history_context,
                    model=gemini_model,
                    style=style,
                    api_key=(gemini_api_key or os.environ.get("GEMINI_API_KEY", "")).strip(),
                    timeout_seconds=gemini_timeout_seconds,
                )
                return {
                    "status": "success",
                    "answer": answer,
                    "sources": sources,
                    "mode_used": "gemini",
                }
            except Exception as e:
                return {
                    "status": "success",
                    "answer": (
                        f"Gemini failed ({e}).\n\n"
                        + self._extractive_summary(results, question)
                    ),
                    "sources": sources,
                    "mode_used": "extractive_fallback",
                }

        try:
            answer = self._ollama_generate(
                question=question,
                context=context,
                history_context=history_context,
                model=ollama_model,
                style=style,
                url=ollama_url,
                timeout_seconds=ollama_timeout_seconds,
                num_predict=ollama_num_predict,
                num_ctx=ollama_num_ctx,
            )
            if not answer:
                raise RuntimeError("Empty response from Ollama")
            return {
                "status": "success",
                "answer": answer,
                "sources": sources,
                "mode_used": "ollama",
            }
        except Exception as e:
            return {
                "status": "success",
                "answer": (
                    f"Ollama failed ({e}).\n\n"
                    + self._extractive_summary(results, question)
                ),
                "sources": sources,
                "mode_used": "extractive_fallback",
            }
