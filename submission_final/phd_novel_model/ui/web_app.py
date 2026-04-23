import json
import re
import time
import urllib.error
import urllib.request

import streamlit as st


def normalize_dna(raw: str) -> str:
    if not raw:
        return ""
    # Remove FASTA headers and whitespace
    lines = raw.splitlines()
    no_headers = "".join([ln.strip() for ln in lines if not ln.strip().startswith(">")])
    return re.sub(r"\s+", "", no_headers).upper()


def post_json(url: str, payload: dict, timeout_s: int = 30) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", "ignore")
            return json.loads(body)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except Exception as e:
        raise RuntimeError(str(e)) from e


def get_json(url: str, timeout_s: int = 30) -> dict:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = resp.read().decode("utf-8", "ignore")
            return json.loads(body)
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except Exception as e:
        raise RuntimeError(str(e)) from e


def get_text(url: str, timeout_s: int = 30) -> str:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.read().decode("utf-8", "ignore")
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "ignore")
        raise RuntimeError(f"HTTP {e.code}: {detail}") from e
    except Exception as e:
        raise RuntimeError(str(e)) from e


# Page Config
st.set_page_config(page_title="GenomeGPT Research UI", layout="wide")

st.title("GenomeGPT — Research Prediction Dashboard")
st.caption("This Streamlit UI calls the same FastAPI backend as the HTML app (`/predict`, `/feedback`).")

# Sidebar
st.sidebar.header("Backend")
api_base = st.sidebar.text_input("FastAPI base URL", value="http://127.0.0.1:8000")
demo_mode = st.sidebar.toggle("Demo mode", value=True, help="Demo mode allows short/empty DNA input.")

st.sidebar.divider()
st.sidebar.header("Run metadata")
patient_id = st.sidebar.text_input("Patient ID", value="PT-0001")
run_tag = st.sidebar.text_input("Run tag (optional)", value="")

if "rag_chat_history" not in st.session_state:
    st.session_state["rag_chat_history"] = []

tab_predict, tab_rag_chat, tab_export, tab_history, tab_feedback = st.tabs(
    ["Predict", "RAG Chat", "Export", "History", "Feedback"]
)

with tab_predict:
    st.subheader("Patient inputs")

    col1, col2, col3 = st.columns(3)
    with col1:
        name = st.text_input("Name", value="Anonymous")
        age = st.number_input("Age", min_value=0, max_value=120, value=54, step=1)
    with col2:
        bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=32.4, step=0.1)
        hba1c = st.number_input("HbA1c", min_value=3.0, max_value=20.0, value=6.8, step=0.1)
    with col3:
        family_history = st.selectbox("Family history", options=[0, 1], index=1)
        sedentary_hours = st.number_input("Sedentary (hrs/day)", min_value=0.0, max_value=24.0, value=6.0, step=0.5)

    st.markdown("**Genomics input**")
    dna_upload = st.file_uploader("Upload FASTA/TXT (optional)", type=["fasta", "fa", "fna", "ffn", "txt"])
    dna_text = st.text_area("DNA sequence (FASTA or raw)", height=140, placeholder="Paste A/C/G/T/N sequence (FASTA headers supported).")

    raw_dna = ""
    if dna_upload is not None:
        raw_dna = dna_upload.read().decode("utf-8", "ignore")
        st.info("Loaded DNA from uploaded file.")
    elif dna_text:
        raw_dna = dna_text

    dna = normalize_dna(raw_dna)

    if dna:
        invalid = re.sub(r"[ACGTN]", "", dna)
        if invalid:
            st.error("DNA contains invalid characters. Allowed: A/C/G/T/N.")
        st.caption(f"Sequence length: {len(dna)} bases")
        if len(dna) < 20:
            st.warning("DNA is very short (<20 bases). For research results, use longer sequences.")
    else:
        if not demo_mode:
            st.warning("DNA is required in research mode.")

    can_run = st.button("Run prediction", type="primary", use_container_width=True)

    if can_run:
        if (not dna) and demo_mode:
            dna = "ATCG"
        if (not dna) and (not demo_mode):
            st.stop()

        payload = {
            "patient_id": patient_id,
            "name": name,
            "dna": dna,
            "bmi": float(bmi),
            "age": int(age),
            "hba1c": float(hba1c),
            "family_history": int(family_history),
            "sedentary_hours": float(sedentary_hours),
        }

        with st.spinner("Calling backend /predict …"):
            t0 = time.time()
            result = post_json(f"{api_base.rstrip('/')}/predict", payload)
            dt = time.time() - t0

        st.session_state["last_run"] = {
            "patient_id": patient_id,
            "name": name,
            "mode": "demo" if demo_mode else "research",
            "run_tag": run_tag,
            "api_base": api_base,
            "input": payload,
            "output": result,
            "latency_s": dt,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }

        c1, c2, c3 = st.columns(3)
        c1.metric("Genomic risk", f"{result.get('genomic_risk_score', 0)*100:.0f}%")
        c2.metric("Phenotypic risk", f"{result.get('phenotypic_risk_score', 0)*100:.0f}%")
        c3.metric("Fusion risk", f"{result.get('final_risk_score', 0)*100:.1f}%")

        st.markdown("**Detected markers**")
        st.write(result.get("high_impact_snps", []))

        st.markdown("**Clinical insight (RAG)**")
        st.text(result.get("clinical_insight", ""))

with tab_export:
    st.subheader("Export last run")
    last_run = st.session_state.get("last_run")
    if not last_run:
        st.info("Run a prediction first.")
    else:
        st.json(last_run)
        st.download_button(
            "Download JSON report",
            data=json.dumps(last_run, indent=2).encode("utf-8"),
            file_name=f"genomegpt_report_{re.sub(r'[^a-zA-Z0-9_-]', '_', patient_id)}.json",
            mime="application/json",
            use_container_width=True,
        )

with tab_rag_chat:
    st.subheader("RAG Chat")
    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1, 1, 1, 1])
    with ctrl1:
        rag_mode = st.selectbox("Mode", options=["ollama", "gemini", "extractive"], index=0)
    with ctrl2:
        rag_style = st.selectbox("Style", options=["thesis", "concise"], index=0)
    with ctrl3:
        if rag_mode == "gemini":
            model_name = st.text_input("Model", value="gemini-2.5-flash")
        elif rag_mode == "ollama":
            model_name = st.text_input("Model", value="llama3.2:1b")
        else:
            model_name = "extractive"
            st.text_input("Model", value="extractive", disabled=True)
    with ctrl4:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state["rag_chat_history"] = []

    gemini_api_key = ""
    if rag_mode == "gemini":
        gemini_api_key = st.text_input(
            "Gemini API key (optional, else GEMINI_API_KEY env var)",
            value="",
            type="password",
        ).strip()

    for msg in st.session_state.get("rag_chat_history", []):
        role = msg.get("role", "assistant")
        content = msg.get("content", "")
        with st.chat_message("user" if role == "user" else "assistant"):
            st.write(content)
            if role == "assistant":
                sources = msg.get("sources", [])
                if sources:
                    with st.expander("Sources"):
                        st.dataframe(sources, use_container_width=True)

    question = st.chat_input("Ask a research question...")
    if question:
        user_text = question.strip()
        if user_text:
            st.session_state["rag_chat_history"].append({"role": "user", "content": user_text})

            # Keep only role/content when sending history to backend.
            chat_payload = []
            for m in st.session_state["rag_chat_history"][-10:]:
                role = str(m.get("role", "")).strip()
                content = str(m.get("content", "")).strip()
                if role in {"user", "assistant"} and content:
                    chat_payload.append({"role": role, "content": content})

            payload = {
                "question": user_text,
                "k": 3,
                "mode": rag_mode,
                "style": rag_style,
                "ollama_model": model_name if rag_mode == "ollama" else "llama3.2:1b",
                "ollama_url": "http://127.0.0.1:11434/api/chat",
                "ollama_timeout_seconds": 900,
                "ollama_num_predict": 220,
                "ollama_num_ctx": 1024,
                "gemini_model": model_name if rag_mode == "gemini" else "gemini-2.5-flash",
                "gemini_api_key": gemini_api_key,
                "gemini_timeout_seconds": 120,
                "max_context_chars": 900,
                "chat_history": chat_payload,
            }
            request_timeout = 930 if rag_mode == "ollama" else 180
            with st.spinner("Calling backend /rag_chat ..."):
                res = post_json(
                    f"{api_base.rstrip('/')}/rag_chat",
                    payload,
                    timeout_s=request_timeout,
                )

            st.session_state["rag_chat_history"].append(
                {
                    "role": "assistant",
                    "content": res.get("answer", ""),
                    "mode_used": res.get("mode_used", "unknown"),
                    "sources": res.get("sources", []),
                }
            )
            st.rerun()

with tab_history:
    st.subheader("Recent predictions from backend")
    try:
        history = get_json(f"{api_base.rstrip('/')}/patients?limit=50")
        items = history.get("items", [])
        if not items:
            st.info("No records yet.")
        else:
            st.dataframe(items, use_container_width=True)
            csv_data = get_text(f"{api_base.rstrip('/')}/patients/export?limit=1000")
            st.download_button(
                "Download CSV export",
                data=csv_data.encode("utf-8"),
                file_name="patients_export.csv",
                mime="text/csv",
                use_container_width=True,
            )
    except Exception as e:
        st.error(f"Could not load history: {e}")

with tab_feedback:
    st.subheader("Send feedback (RLHF logging)")
    last_run = st.session_state.get("last_run")
    if last_run:
        st.caption("Feedback will be stored in the SQLite DB via the backend.")
    rating = st.slider("Rating", min_value=1, max_value=5, value=4)
    remarks = st.text_area("Remarks (optional)", height=100, placeholder="What was correct/incorrect? What should be emphasized?")

    if st.button("Submit feedback", use_container_width=True):
        insight = ""
        if last_run:
            insight = last_run.get("output", {}).get("clinical_insight", "")

        fb_payload = {
            "patient_id": patient_id,
            "insight": insight,
            "rating": int(rating),
            "remarks": remarks.strip() or "",
            "comments": remarks.strip() or "",
        }
        with st.spinner("Calling backend /feedback …"):
            res = post_json(f"{api_base.rstrip('/')}/feedback", fb_payload)
        st.success(res.get("status", "Feedback recorded"))
