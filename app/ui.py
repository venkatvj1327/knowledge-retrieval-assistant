"""Thin Streamlit UI over the same Pipeline the CLI uses.

  streamlit run app/ui.py

Sidebar: pipeline version (with rollback), role, generator, and simulated faults.
Main: question -> answer, citations, route, fallbacks, and the candidate pool.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.config import active_version, load_config, set_active_version
from app.index import Reranker
from app.pipeline import FAULTS, Pipeline

st.set_page_config(page_title="Support Knowledge Assistant", layout="wide")


@st.cache_resource
def _reranker() -> Reranker:
    return Reranker()


@st.cache_resource
def _pipeline(version: str, llm_mode: str) -> Pipeline:
    return Pipeline(load_config(version), llm_mode=llm_mode, reranker=_reranker(), log=True)


st.sidebar.title("Pipeline")
active = active_version()
version = st.sidebar.selectbox("Version", ["v1", "v2"], index=["v1", "v2"].index(active))
c1, c2 = st.sidebar.columns(2)
if c1.button("Roll back to v1"):
    set_active_version("v1")
    st.sidebar.success("Active version is now v1")
if c2.button("Roll forward to v2"):
    set_active_version("v2")
    st.sidebar.success("Active version is now v2")
st.sidebar.caption(f"Active on disk: {active_version()}")

role = st.sidebar.selectbox("Role", ["agent", "customer", "engineer"], index=0)
llm_mode = st.sidebar.selectbox("Generator", ["stub", "auto", "openrouter"], index=0,
                                help="stub = offline extractive; auto = OpenRouter model if OPENROUTER_API_KEY is set")
st.sidebar.markdown("**Simulate failures**")
faults = {f for f in sorted(FAULTS) if st.sidebar.checkbox(f, key=f"fault-{f}")}

st.title("Support Knowledge Assistant")
st.caption("Answers come only from the synthetic support corpus. Every claim is cited, and the assistant says "
           "'I don't know' when the sources do not answer.")

question = st.text_input("Question", placeholder="e.g. What does error E-4071 mean on the NetHub R7?")
if st.button("Ask", type="primary") and question.strip():
    pipe = _pipeline(version, llm_mode)
    ans = pipe.answer(question.strip(), role=role, faults=faults)

    st.subheader("Answer" if not ans.refused else "Answer (refused: sources do not support one)")
    st.markdown(ans.text.replace("\n", "  \n"))

    m = st.columns(5)
    m[0].metric("Version", ans.pipeline_version)
    m[1].metric("Model", ans.model)
    m[2].metric("Route", ans.route_rule)
    m[3].metric("Latency", f"{ans.latency_ms:.0f} ms")
    m[4].metric("Fallbacks", len(ans.fallbacks))

    if ans.citations:
        st.markdown("**Sources**")
        st.dataframe(pd.DataFrame(ans.citations), use_container_width=True, hide_index=True)
    if ans.fallbacks:
        st.warning("Fallbacks used: " + "; ".join(ans.fallbacks))
    if ans.sanitizer_flags:
        st.info(f"Sanitiser removed {len(ans.sanitizer_flags)} instruction-like line(s) from retrieved text.")
    if ans.dropped_sentences:
        st.info("Dropped uncited sentences: " + " | ".join(ans.dropped_sentences))

    with st.expander("Candidate pool (after re-rank or fusion)"):
        st.dataframe(pd.DataFrame(ans.candidates), use_container_width=True, hide_index=True)
    with st.expander("Access and routing detail"):
        st.json({"role": ans.role, "restricted_in_pool": ans.restricted_in_pool,
                 "access_violation": ans.access_violation, "route_reason": ans.route_reason,
                 "score_kind": ans.score_kind, "selected_ids": ans.selected_ids})
