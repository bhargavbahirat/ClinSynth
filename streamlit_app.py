from __future__ import annotations

import os
import re
import shutil
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from agentic_clinical.agents import start_augmentation_run_background
from agentic_clinical.domains import get_domain
from agentic_clinical.llm_client import (
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_BUDGET,
    DEFAULT_GEMINI_MODEL,
    GEMINI_API_KEY_ENV,
    HARD_CAP,
)
from agentic_clinical.runtime_store import (
    RUNS,
    append_user_feedback,
    ensure_runtime_dirs,
    get_augmented_csv_columns,
    get_latest_run_id,
    hydrate_runs_from_disk,
    persist_run_artifacts,
    records_to_csv_string,
)
from agentic_clinical.seed_generator import (
    ensure_original_seed_dataset,
    validate_seed_csv_content,
)

load_dotenv()

APP_TITLE = "ClinSynth"

CLINSYNTH_LOGO_SVG = """
<svg width="34" height="34" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;">
  <rect x="1" y="1" width="38" height="38" rx="10" fill="#FFFFFF" stroke="#C2D7FA" stroke-width="1.5" />
  <line x1="10.5" y1="10.5" x2="20" y2="20" stroke="#4285F4" stroke-width="1.6" stroke-linecap="round" opacity="0.65" />
  <line x1="29.5" y1="10.5" x2="20" y2="20" stroke="#EA4335" stroke-width="1.6" stroke-linecap="round" opacity="0.65" />
  <line x1="10.5" y1="29.5" x2="20" y2="20" stroke="#FBBC04" stroke-width="1.6" stroke-linecap="round" opacity="0.75" />
  <line x1="29.5" y1="29.5" x2="20" y2="20" stroke="#34A853" stroke-width="1.6" stroke-linecap="round" opacity="0.65" />
  <circle cx="20" cy="20" r="13.4" stroke="#DADCE0" stroke-width="1.1" stroke-dasharray="2.5 2.5" />
  <path d="M17.5 12.5C17.5 11.95 17.95 11.5 18.5 11.5H21.5C22.05 11.5 22.5 11.95 22.5 12.5V17.5H27.5C28.05 17.5 28.5 17.95 28.5 18.5V21.5C28.5 22.05 28.05 22.5 27.5 22.5H22.5V27.5C22.5 28.05 22.05 28.5 21.5 28.5H18.5C17.95 28.5 17.5 28.05 17.5 27.5V22.5H12.5C11.95 22.5 11.5 22.05 11.5 21.5V18.5C11.5 17.95 11.95 17.5 12.5 17.5H17.5V12.5Z" fill="#1A73E8" />
  <circle cx="20" cy="20" r="2.1" fill="#FFFFFF" />
  <circle cx="10.5" cy="10.5" r="3" fill="#4285F4" stroke="#FFFFFF" stroke-width="1" />
  <circle cx="29.5" cy="10.5" r="3" fill="#EA4335" stroke="#FFFFFF" stroke-width="1" />
  <circle cx="10.5" cy="29.5" r="3" fill="#FBBC04" stroke="#FFFFFF" stroke-width="1" />
  <circle cx="29.5" cy="29.5" r="3" fill="#34A853" stroke="#FFFFFF" stroke-width="1" />
</svg>
"""

st.set_page_config(
    page_title=APP_TITLE,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Google-Centric Header Banner (Extended down to bottom divider line) & Distinct Parameter Side Panel
st.markdown(
    f"""
    <style>
      section[data-testid="stSidebar"] {{
        background-color: #EAF1FB !important;
        border-right: 1px solid #BDD3F8 !important;
      }}
      .clinsynth-header {{
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid #BDC1C6;
        background: linear-gradient(90deg, #D2E3FC 0%, #FAD2CF 34%, #FEEFC3 67%, #CEEAD6 100%);
        margin-bottom: 1.25rem;
      }}
      .google-bar {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        height: 6px;
      }}
      .g-blue {{ background: #4285F4; }}
      .g-red {{ background: #EA4335; }}
      .g-yellow {{ background: #FBBC04; }}
      .g-green {{ background: #34A853; }}
      .clinsynth-header-body {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.75rem 1.25rem;
      }}
      .clinsynth-brand {{
        display: inline-flex;
        align-items: center;
        gap: 0.65rem;
        font-size: 1.35rem;
        font-weight: 800;
        color: #202124;
        letter-spacing: -0.01em;
      }}
      .clinsynth-sub {{
        font-size: 0.8rem;
        font-weight: 600;
        color: #3C4043;
      }}
    </style>
    <div class="clinsynth-header">
      <div class="google-bar">
        <div class="g-blue"></div>
        <div class="g-red"></div>
        <div class="g-yellow"></div>
        <div class="g-green"></div>
      </div>
      <div class="clinsynth-header-body">
        <div class="clinsynth-brand">{CLINSYNTH_LOGO_SVG}<span>{APP_TITLE}</span></div>
        <div class="clinsynth-sub">Google Gemini Multi-Agent Pipeline · Clinical &amp; Custom CSV Ready</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _init_app_state() -> None:
    if "initialized" not in st.session_state:
        ensure_original_seed_dataset()
        ensure_runtime_dirs()
        hydrate_runs_from_disk()
        st.session_state["initialized"] = True
        st.session_state["active_run_id"] = get_latest_run_id()
        st.session_state["seed_row_limit"] = 10
        st.session_state["multiplier"] = 2
        st.session_state["user_profile"] = None


def _parse_verdict_bullets(rationale: str) -> List[str]:
    if not rationale or not rationale.strip():
        return []
    lines = [
        re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", ln).strip()
        for ln in rationale.splitlines()
    ]
    lines = [ln for ln in lines if ln]
    if len(lines) >= 2:
        return lines
    single = lines[0] if lines else rationale.strip()
    parts = [
        re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", s).strip()
        for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", single)
    ]
    return [p for p in parts if p] or [single]


def _compute_seed_metrics(df: pd.DataFrame) -> Dict[str, Any]:
    row_count = int(len(df))
    col_count = int(len(df.columns))
    total_cells = row_count * col_count
    populated_cells = 0
    numeric_cols = 0
    text_cols = 0
    total_distinct = 0

    for col in df.columns:
        vals = [str(v).strip() for v in df[col].tolist() if pd.notna(v) and str(v).strip() != ""]
        populated_cells += len(vals)
        total_distinct += len(set(vals))
        is_num = bool(vals) and all(
            bool(re.match(r"^-?\d+(?:\.\d+)?%?$", v.replace(",", ""))) for v in vals
        )
        if is_num:
            numeric_cols += 1
        else:
            text_cols += 1

    completeness_pct = round((populated_cells / total_cells) * 100.0, 1) if total_cells > 0 else 100.0
    avg_distinct = round(total_distinct / col_count, 1) if col_count > 0 else 0.0
    csv_kb = max(0.1, round(len(df.to_csv(index=False).encode("utf-8")) / 1024.0, 1))

    return {
        "row_count": row_count,
        "col_count": col_count,
        "total_cells": total_cells,
        "populated_cells": populated_cells,
        "empty_cells": max(0, total_cells - populated_cells),
        "completeness_pct": completeness_pct,
        "numeric_cols": numeric_cols,
        "text_cols": text_cols,
        "avg_distinct": avg_distinct,
        "csv_kb": csv_kb,
    }


def _render_about_section() -> None:
    st.subheader(APP_TITLE)
    st.markdown(
        "An end-to-end **Google Gemini Multi-Agent Platform** engineered to expand small clinical, "
        "medical, and custom tabular CSV datasets into diverse, schema-validated synthetic records "
        "without copy-pasting raw seed values."
    )
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Agent Topology", "4 Agents + Gate")
    a2.metric("CSV Compatibility", "Any CSV Schema")
    a3.metric("Grounding Audit", "1–5 Gemini Judge")
    a4.metric("Self-Refinement", "Up to 2 Loops")

    st.markdown("#### Specialist Multi-Agent Responsibilities")
    st.markdown(
        "- **🧭 Supervisor Agent:** Orchestrates sub-agent delegation, enforces Gemini call budgets, "
        "coordinates refinement passes, and summarizes batch readiness as structured bullet points.\n"
        "- **🔍 Seed Profiler Agent:** Quantifies any uploaded CSV dataset (rows, columns, data types, "
        "completeness) and designs domain-matched variation dimensions and new synthetic fields.\n"
        "- **🧬 Record Generator Agent:** Synthesizes distinct scenario variants per seed row using "
        "Google Gemini structured JSON output while preserving seed lineage.\n"
        "- **🛡️ QA & Grounding Reviewer:** Validates schema compliance, computes trigram Jaccard diversity, "
        "runs 1–5 Gemini Judge grounding checks, and flags weak rows for automatic regeneration.\n"
        "- **👤 Human Review Gate:** Enables human reviewers to approve verified CSV datasets or request "
        "targeted rework with custom instructions."
    )


_init_app_state()

# --- Frictionless Login / Sign Up & Pre-Start About Portal (Zero Authentication) ---
if not st.session_state.get("user_profile"):
    entry_tab_login, entry_tab_signup, entry_tab_about = st.tabs(
        ["🔑 Log In", "➕ Sign Up", "📘 About Platform"]
    )

    with entry_tab_login:
        st.markdown("#### Welcome Back to Your Workspace")
        st.caption("Instant entry — no password verification or external authentication required.")
        with st.form("login_form"):
            login_email = st.text_input("Work or Research Email", placeholder="researcher@clinical-ai.org")
            login_name = st.text_input("Display Name (Optional)", placeholder="Clinical Reviewer")
            if st.form_submit_button("Log In to Platform", type="primary"):
                email_clean = login_email.strip() or "researcher@medical-synth.ai"
                name_clean = login_name.strip() or email_clean.split("@")[0].replace(".", " ").title()
                st.session_state["user_profile"] = {
                    "name": name_clean,
                    "email": email_clean,
                    "organization": "Clinical Data Science",
                }
                st.rerun()

    with entry_tab_signup:
        st.markdown("#### Create Your Workspace Profile")
        st.caption("Set up your reviewer profile to launch and approve synthetic data batches immediately.")
        with st.form("signup_form"):
            su_name = st.text_input("Full Name", placeholder="Dr. Maya Lin")
            su_email = st.text_input("Work or Research Email", placeholder="maya.lin@clinical-ai.org")
            su_org = st.text_input("Team or Specialty", value="Clinical Data Science")
            if st.form_submit_button("Sign Up & Launch Platform", type="primary"):
                email_clean = su_email.strip() or "researcher@medical-synth.ai"
                name_clean = su_name.strip() or email_clean.split("@")[0].replace(".", " ").title()
                st.session_state["user_profile"] = {
                    "name": name_clean,
                    "email": email_clean,
                    "organization": su_org.strip() or "Clinical Data Science",
                }
                st.rerun()

    with entry_tab_about:
        _render_about_section()

    st.stop()

user_profile = st.session_state["user_profile"]
default_domain = get_domain("clinical_ae_augmentation")
seed_info = ensure_original_seed_dataset()
seed_df: pd.DataFrame = seed_info["dataframe"]
seed_metrics = _compute_seed_metrics(seed_df)
total_seed_rows = max(1, seed_metrics["row_count"])

raw_api_key = os.environ.get(GEMINI_API_KEY_ENV, "").strip()
gemini_configured = bool(raw_api_key) and raw_api_key != "MY_GEMINI_API_KEY"

# --- Left Sidebar: Profile & Generation Parameters with Descriptions ---
with st.sidebar:
    st.markdown(f"**👤 {user_profile['name']}**  \n<small>{user_profile['email']}</small>", unsafe_allow_html=True)
    if st.button("Sign Out", use_container_width=True):
        st.session_state["user_profile"] = None
        st.rerun()

    st.markdown("---")
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;font-weight:800;font-size:1.1rem;color:#202124;">'
        f"{CLINSYNTH_LOGO_SVG}<span>{APP_TITLE}</span></div>",
        unsafe_allow_html=True,
    )
    st.caption("Google Gemini Multi-Agent Pipeline")

    if gemini_configured:
        st.success("Google Gemini Ready (GEMINI_API_KEY active)")
    else:
        st.warning(
            "GEMINI_API_KEY is not set. Add GEMINI_API_KEY to your local .env file and restart Streamlit."
        )

    model_ids = [m["id"] for m in AVAILABLE_GEMINI_MODELS]
    model_labels = {m["id"]: m["label"] for m in AVAILABLE_GEMINI_MODELS}
    default_env_model = os.environ.get("GEMINI_MODEL", "").strip() or DEFAULT_GEMINI_MODEL
    default_idx = model_ids.index(default_env_model) if default_env_model in model_ids else 0

    selected_model = st.selectbox(
        "🤖 Google Gemini Model",
        options=model_ids,
        index=default_idx,
        format_func=lambda mid: model_labels.get(mid, mid),
        help="Selects the Google Gemini model used by the agents to profile schemas, synthesize records, and score seed grounding.",
    )

    st.markdown("#### ⚙️ Batch Size")
    st.caption("Presets to run a fast validation sample or full multi-variant expansion.")
    p_col1, p_col2 = st.columns(2)
    quick_n = min(5, total_seed_rows)
    if p_col1.button(f"{quick_n}×1 Quick", use_container_width=True):
        st.session_state["seed_row_limit"] = quick_n
        st.session_state["multiplier"] = 1
        st.rerun()
    if p_col2.button(f"{total_seed_rows}×3 Full", use_container_width=True):
        st.session_state["seed_row_limit"] = total_seed_rows
        st.session_state["multiplier"] = 3
        st.rerun()

    seed_row_limit = st.slider(
        "🗄️ Seed Rows",
        min_value=1,
        max_value=total_seed_rows,
        value=min(int(st.session_state.get("seed_row_limit", 10)), total_seed_rows),
        help="Number of original rows sampled from your active seed CSV as factual grounding anchors.",
    )
    st.caption("Number of source rows sampled from your active seed CSV.")
    st.session_state["seed_row_limit"] = seed_row_limit

    multiplier = st.slider(
        "🧬 Variants per Seed Row",
        min_value=1,
        max_value=12,
        value=int(st.session_state.get("multiplier", 2)),
        help="How many distinct synthetic scenario variants are generated from each sampled seed row.",
    )
    st.caption("Distinct synthetic scenario variants generated per sampled seed row.")
    st.session_state["multiplier"] = multiplier

    shuffle_seed = st.checkbox(
        "🔀 Shuffle seed row order",
        value=False,
        help="Randomizes which rows are sampled from the seed CSV instead of reading sequentially from row 1.",
    )
    st.caption("Randomizes seed row sampling order instead of sequential selection.")

    target_records = seed_row_limit * multiplier
    projected_calls = target_records * 2
    exceeds_default = projected_calls > DEFAULT_BUDGET
    exceeds_hard_cap = projected_calls > HARD_CAP

    st.info(
        f"**📊 Output Batch:** `{target_records}` synthetic records  \n"
        f"<small>Total synthetic records generated ({seed_row_limit} seed rows × {multiplier} variants), "
        f"using ~{projected_calls} Gemini calls (Budget: {DEFAULT_BUDGET} / Cap: {HARD_CAP}).</small>",
    )

    allow_budget_override = False
    if exceeds_hard_cap:
        st.error(
            f"Projected calls ({projected_calls}) exceed the {HARD_CAP}-call hard cap. "
            "Reduce Seed Rows or Variants per Seed Row."
        )
    elif exceeds_default:
        allow_budget_override = st.checkbox(
            f"Approve extended call budget (up to {HARD_CAP} calls)",
            value=False,
        )

    active_run_id = st.session_state.get("active_run_id") or get_latest_run_id()
    active_run = RUNS.get(active_run_id) if active_run_id else None
    is_running = bool(active_run and active_run.get("status") in ("queued", "running"))

    start_disabled = (
        is_running
        or not gemini_configured
        or exceeds_hard_cap
        or (exceeds_default and not allow_budget_override)
    )

    if st.button(
        "Generating..." if is_running else "▶ Generate Synthetic Records",
        type="primary",
        disabled=start_disabled,
        use_container_width=True,
    ):
        cfg = {
            "model": selected_model,
            "multiplier": multiplier,
            "seedRowLimit": seed_row_limit,
            "shuffleSeed": shuffle_seed,
            "allowBudgetOverride": allow_budget_override,
        }
        seed_records = seed_df.to_dict(orient="records")[:seed_row_limit]
        started = start_augmentation_run_background(cfg, seed_records)
        st.session_state["active_run_id"] = started["runId"]
        st.rerun()

    if RUNS:
        st.markdown("---")
        sorted_runs = sorted(
            RUNS.values(),
            key=lambda r: str(r.get("createdAt", "")),
            reverse=True,
        )[:8]
        run_options = [r["runId"] for r in sorted_runs]
        curr_idx = run_options.index(active_run_id) if active_run_id in run_options else 0
        chosen_run_id = st.selectbox(
            "🕒 Recent Batches",
            options=run_options,
            index=curr_idx,
            format_func=lambda rid: (
                f"{rid[-8:]} · {len(RUNS[rid].get('records', []))} rows · {RUNS[rid].get('status')}"
            ),
        )
        if chosen_run_id != active_run_id:
            st.session_state["active_run_id"] = chosen_run_id
            st.rerun()

# Refresh active run reference
active_run_id = st.session_state.get("active_run_id") or get_latest_run_id()
active_run = RUNS.get(active_run_id) if active_run_id else None
is_running = bool(active_run and active_run.get("status") in ("queued", "running"))
active_domain_dict: Dict[str, Any] = (
    active_run.get("domain")
    if active_run and isinstance(active_run.get("domain"), dict)
    else default_domain.to_frontend_dict()
)

# --- Main Workspace Header & Tabs ---
st.caption(
    f"Active Seed Profile: `{seed_metrics['row_count']} rows × {seed_metrics['col_count']} columns` "
    f"(`{seed_metrics['completeness_pct']}%` completeness · "
    f"{'Default clinical seed' if seed_info['is_original'] else 'Custom uploaded CSV'}) · "
    f"Active Schema: `{active_domain_dict.get('name', default_domain.name)}`"
)

tab_workspace, tab_seed, tab_quality, tab_records, tab_about = st.tabs(
    [
        "🧭 Workspace & Workflow Graph",
        f"🗄️ Seed Data ({seed_metrics['row_count']})",
        "🛡️ Quality Summary",
        f"📄 Generated Records ({len(active_run.get('records', [])) if active_run else 0})",
        "📘 About Platform",
    ]
)

# --- Tab 1: Workspace & Live Multi-Agent Workflow Graph ---
with tab_workspace:
    if not active_run:
        st.info(
            "Ready to synthesize domain-grounded records. Upload any custom CSV in the **Seed Data** tab "
            "(or use the default 30-row clinical dataset), configure your Gemini parameters in the left sidebar, "
            "and click **Generate Synthetic Records**."
        )
    else:
        prog = active_run.get("progress", {})
        pct = int(prog.get("percent", 0))

        if is_running:
            st.subheader(prog.get("headline", "Executing multi-agent workflow..."))
            st.progress(max(0, min(100, pct)), text=f"{pct}% — {prog.get('detail', '')}")
        elif active_run["status"] in ("failed", "refused_budget"):
            st.error(
                f"**{active_run.get('verdict') or 'Run Stopped'}:** "
                f"{active_run.get('errorMessage') or active_run.get('verdictRationale', '')}"
            )
        else:
            q_rep = active_run.get("qualityReport") or {}
            val_rep = q_rep.get("validation") or {}
            judge_rep = q_rep.get("judge") or {}
            div_rep = q_rep.get("diversity") or {}

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Generated Records",
                len(active_run.get("records", [])),
                f"{active_run.get('seedRowCount', 0)} seeds × {active_run['config']['multiplier']}",
            )
            k2.metric(
                "Validation Pass Rate",
                f"{round(val_rep.get('rulePassRate', 0.0) * 100, 1)}%",
                f"{val_rep.get('passCount', 0)} pass · {val_rep.get('failCount', 0)} fail",
            )
            mean_g = judge_rep.get("meanGroundingScore")
            k3.metric(
                "Seed Grounding",
                f"{mean_g:.2f} / 5" if mean_g is not None else "—",
                f"Quality {judge_rep.get('meanQualityScore') or '—'}/5",
            )
            k4.metric(
                "Narrative Diversity",
                f"{div_rep.get('meanPairwiseJaccardDistance', 0.0):.3f}",
                f"{(q_rep.get('duplicates') or {}).get('exactDuplicateCount', 0)} exact duplicates",
            )

            bullets = _parse_verdict_bullets(str(active_run.get("verdictRationale") or ""))
            with st.container(border=True):
                st.markdown(
                    f"#### 🧭 Agent Supervisor Verdict (`{active_run.get('verdict', 'Pending')}` · "
                    f"{active_domain_dict.get('title', '')})"
                )
                if bullets:
                    st.markdown("\n".join(f"- {b}" for b in bullets))

            dl_c1, dl_c2, _ = st.columns([1, 1, 2])
            csv_cols = get_augmented_csv_columns(active_run)
            csv_bytes = records_to_csv_string(active_run.get("records", []), csv_cols).encode(
                "utf-8"
            )
            dl_c1.download_button(
                "⬇ Download Generated CSV",
                data=csv_bytes,
                file_name=f"{active_run['runId']}_generated.csv",
                mime="text/csv",
                use_container_width=True,
            )
            if active_run.get("status") == "accepted":
                dl_c2.download_button(
                    "⬇ Download Approved CSV",
                    data=csv_bytes,
                    file_name=f"{active_run['runId']}_approved.csv",
                    mime="text/csv",
                    use_container_width=True,
                )

        # Compact 3 Specialist Sub-Agent Cards with Agent Icons
        sub_agents = active_run.get("subAgents", {})
        c_prof, c_gen, c_qa = st.columns(3)
        agent_icons = {
            "profiler": "🔍",
            "generation_runner": "🧬",
            "qa_evaluator": "🛡️",
        }
        for col_ui, key in (
            (c_prof, "profiler"),
            (c_gen, "generation_runner"),
            (c_qa, "qa_evaluator"),
        ):
            card = sub_agents.get(key, {})
            with col_ui.container(border=True):
                st.markdown(
                    f"**{agent_icons[key]} {card.get('title', key)}** · `{card.get('status', 'idle')}`"
                )
                st.caption(card.get("summaryText", ""))
                st.caption(
                    f"Task calls: `{card.get('callsExecuted', 0)}` · "
                    f"Gemini calls: `{card.get('llmCallsExecuted', 0)}` · "
                    f"`{card.get('durationMs', 0)} ms`"
                )

        # Live Multi-Agent Workflow & Call Trace Graph
        with st.container(border=True):
            g_hdr1, g_hdr2, g_hdr3 = st.columns([3, 1, 1])
            budget_snap = active_run.get("budget", {})
            total_delegations = sum(
                int(sub_agents.get(k, {}).get("callsExecuted", 0))
                for k in ("profiler", "generation_runner", "qa_evaluator")
            )
            g_hdr1.markdown(
                "#### 🔀 Multi-Agent Workflow & Call Trace Graph  \n"
                f"<small>Delegations: `{total_delegations}` · "
                f"Gemini API Calls: `{budget_snap.get('totalCalls', 0)}/{budget_snap.get('defaultBudget', DEFAULT_BUDGET)}` · "
                f"Refinement Loops: `{active_run.get('refinementIterationsCompleted', 0)}/{active_run.get('maxRefinementIterations', 2)}`</small>",
                unsafe_allow_html=True,
            )
            show_dot = g_hdr2.toggle("View .dot Source", value=False)
            dot_str = active_run.get("dotGraph", "")
            if dot_str:
                g_hdr3.download_button(
                    "Export .dot",
                    data=dot_str.encode("utf-8"),
                    file_name=f"{active_run['runId']}_workflow.dot",
                    mime="text/vnd.graphviz",
                    use_container_width=True,
                )

            if dot_str:
                if show_dot:
                    st.code(dot_str, language="dot")
                else:
                    st.graphviz_chart(dot_str, use_container_width=True)

        # Human Review Controls (Approve or Request Rework)
        if active_run.get("status") == "awaiting_human_review":
            with st.container(border=True):
                st.markdown("#### 👤 Human Review & Sign-Off")
                rev_c1, rev_c2 = st.columns([1, 2])
                with rev_c1:
                    if st.button(
                        "✓ Approve Dataset",
                        type="primary",
                        use_container_width=True,
                    ):
                        append_user_feedback(
                            {
                                "id": f"fb-{int(time.time() * 1000)}",
                                "timestamp": datetime.now(timezone.utc).isoformat(),
                                "runId": active_run["runId"],
                                "decision": "accept",
                                "comment": f"Approved by {user_profile['name']} in Streamlit console.",
                            }
                        )
                        active_run["status"] = "accepted"
                        active_run["verdict"] = "Approved"
                        persist_run_artifacts(active_run)
                        st.rerun()

                with rev_c2:
                    with st.expander("Request Targeted Rework with Reviewer Critique"):
                        rework_note = st.text_area(
                            "Rework Instructions",
                            placeholder="e.g., Make synthesized narratives more concise and clearly state the recommended follow-up action.",
                        )
                        rec_ids = [r["augmented_id"] for r in active_run.get("records", [])]
                        targeted = st.multiselect(
                            "Optional: Specific Record IDs to Regenerate",
                            options=rec_ids,
                        )
                        if st.button("Submit Rework Run"):
                            if not rework_note.strip():
                                st.warning("Please enter rework instructions before submitting.")
                            else:
                                append_user_feedback(
                                    {
                                        "id": f"fb-{int(time.time() * 1000)}",
                                        "timestamp": datetime.now(timezone.utc).isoformat(),
                                        "runId": active_run["runId"],
                                        "decision": "rework",
                                        "comment": rework_note.strip(),
                                        "targetRecordIds": targeted,
                                    }
                                )
                                active_run["status"] = "rework_requested"
                                persist_run_artifacts(active_run)
                                rework_cfg = {
                                    **active_run["config"],
                                    "reworkFromRunId": active_run["runId"],
                                    "humanFeedback": rework_note.strip(),
                                }
                                limit = int(rework_cfg.get("seedRowLimit", len(seed_df)))
                                new_run = start_augmentation_run_background(
                                    rework_cfg,
                                    seed_df.to_dict(orient="records")[:limit],
                                )
                                st.session_state["active_run_id"] = new_run["runId"]
                                st.rerun()

# --- Tab 2: Schema-Agnostic Seed Dataset Upload & Quantifiable Profile ---
with tab_seed:
    st.subheader("Seed Dataset & Quantitative Profile")
    st.caption(
        "Schema-agnostic CSV upload: bring any valid CSV with a header row and at least 1 data row—"
        "no predefined schema required."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Seed Rows", seed_metrics["row_count"])
    m2.metric(
        "Total Columns",
        seed_metrics["col_count"],
        f"{seed_metrics['numeric_cols']} numeric · {seed_metrics['text_cols']} text/cat",
    )
    m3.metric(
        "Data Completeness",
        f"{seed_metrics['completeness_pct']}%",
        f"{seed_metrics['populated_cells']}/{seed_metrics['total_cells']} cells",
    )
    m4.metric(
        "Avg Distinct / Col",
        seed_metrics["avg_distinct"],
        f"~{seed_metrics['csv_kb']} KB CSV",
    )

    up_c1, up_c2 = st.columns([3, 1])
    uploaded = up_c1.file_uploader("Upload Any Custom Seed CSV", type=["csv"])
    if uploaded is not None:
        raw_csv = uploaded.getvalue().decode("utf-8", errors="replace")
        valid, errs, cleaned = validate_seed_csv_content(raw_csv)
        if not valid:
            for err in errs:
                st.error(err)
        else:
            cleaned.to_csv(seed_info["active_path"], index=False)
            up_metrics = _compute_seed_metrics(cleaned)
            st.session_state["seed_row_limit"] = min(10, len(cleaned))
            st.success(
                f"Dataset loaded: {up_metrics['row_count']} rows, {up_metrics['col_count']} columns, "
                f"{up_metrics['populated_cells']}/{up_metrics['total_cells']} populated cells "
                f"({up_metrics['completeness_pct']}% completeness, ~{up_metrics['csv_kb']} KB)."
            )
            st.rerun()

    if not seed_info["is_original"]:
        if up_c2.button("Reset to Default 30-Row Seed", use_container_width=True):
            shutil.copyfile(seed_info["original_path"], seed_info["active_path"])
            st.session_state["seed_row_limit"] = 10
            st.rerun()

    st.dataframe(seed_df, use_container_width=True, hide_index=True)

# --- Tab 3: Quality Summary ---
with tab_quality:
    if not active_run or not active_run.get("qualityReport"):
        st.info("Quality metrics appear here once a batch completes evaluation.")
    else:
        if active_run.get("domain"):
            dom = active_run["domain"]
            st.markdown(
                f"**Inferred / Active Schema:** `{dom.get('name')}` — **{dom.get('title')}**  \n"
                f"<small>{dom.get('description')}</small>",
                unsafe_allow_html=True,
            )

        qr = active_run["qualityReport"]
        q1, q2 = st.columns(2)
        with q1:
            st.markdown("#### Field Validation Breakdown")
            fb_rows = [
                {"Field": col, **counts}
                for col, counts in (qr["validation"].get("fieldBreakdown") or {}).items()
            ]
            st.dataframe(pd.DataFrame(fb_rows), use_container_width=True, hide_index=True)

            st.markdown("#### Duplicate & Diversity Analysis")
            st.json(
                {
                    "diversity": qr.get("diversity"),
                    "duplicates": qr.get("duplicates"),
                    "variationCoverage": {
                        "uniqueVariantsObserved": qr["variationCoverage"]["uniqueVariantsObserved"],
                        "totalPossibleVariants": qr["variationCoverage"]["totalPossibleVariants"],
                        "variantCoverageRatio": qr["variationCoverage"]["variantCoverageRatio"],
                    },
                }
            )
        with q2:
            st.markdown("#### Generated Categorical Distributions (%)")
            st.json((qr.get("distributions") or {}).get("generatedDistributions", {}))

            if active_run.get("refinementHistory"):
                st.markdown("#### Targeted Refinement History")
                st.dataframe(
                    pd.DataFrame(active_run["refinementHistory"]),
                    use_container_width=True,
                    hide_index=True,
                )

# --- Tab 4: Generated Synthetic Records ---
with tab_records:
    if not active_run or not active_run.get("records"):
        st.info("No synthetic records generated yet.")
    else:
        recs_df = pd.DataFrame(active_run["records"])
        status_filter = st.selectbox(
            "Filter by Validation Status",
            options=["all", "pass", "warn", "fail"],
            index=0,
        )
        if status_filter != "all":
            recs_df = recs_df[recs_df["validation_status"] == status_filter]
        st.dataframe(recs_df, use_container_width=True, hide_index=True)

# --- Tab 5: Dedicated About Platform Page ---
with tab_about:
    _render_about_section()

# Poll cleanly while background LangGraph workflow is active
if is_running:
    time.sleep(0.8)
    st.rerun()
