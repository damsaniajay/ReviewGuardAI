import copy
import json
import uuid
import pandas as pd
import streamlit as st

from src.ingestion.csv_loader import load_reviews
from src.database.repository import (
    save_review, save_assessment, list_assessments, get_case,
    save_human_review, save_submission_tracking
)
from src.orchestration.pipeline import ReviewPipeline
from src.config import settings
from src.policy.indexer import rebuild_policy_index, ingest_document, list_sources, delete_source
from pathlib import Path
import tempfile
from src.reporting.report import make_report, make_finding_rows, make_review_summary_row
from src.orchestration.chatbot import answer_policy_question
from src.policy.taxonomy import get_taxonomy, save_session_taxonomy, clear_session_taxonomy, has_session_taxonomy

st.set_page_config(page_title="ReviewGuard AI", page_icon="🛡️", layout="wide")

SAMPLE_REVIEWS_CSV = """review_id,review_text,rating,product_title,source_platform,review_date,verified_purchase
R001,"The item works well, but delivery took much longer than expected.",3,Wireless Mouse,ExampleMart,2026-01-10,true
R002,"Never received my order, no refund given.",1,Desk Lamp,ExampleMart,2026-01-11,true
R003,"Great product! Exactly as described and arrived in perfect condition.",5,Desk Lamp,ExampleMart,2026-01-12,true
"""

SAMPLE_TAXONOMY_JSON = """{
  "labels": [
    {"id": "BILLING_DISPUTE", "description": "Content about being charged incorrectly or billing disagreements."},
    {"id": "WARRANTY_CLAIM", "description": "Content about invoking or discussing a product warranty."}
  ]
}"""

# Per-browser-session identity. Streamlit keeps session_state isolated per connected browser
# session even though one server process serves everyone - this id is what keeps one client's
# uploaded documents, reviews and results from ever appearing to another client on the same
# deployed app. Never persisted anywhere outside this session's memory.
if "session_id" not in st.session_state:
    st.session_state["session_id"] = uuid.uuid4().hex
session_id = st.session_state["session_id"]

st.title("🛡️ ReviewGuard AI")
st.markdown(
    "#### Stop letting off-topic reviews drag down your rating — find the ones that aren't really about your product."
)
st.caption(
    "A large share of 1-star reviews aren't about product quality at all — they're shipping complaints, refund "
    "disputes, or seller-service rants mis-filed as product reviews. Most review platforms' own guidelines say "
    "those don't belong there. Finding them by hand across a full catalog doesn't scale. This tool does it for "
    "you, against **your own** policy documents — then a human always makes the final call. No auto-removal, "
    "no guaranteed outcome, no decision made without a person signing off."
)

hc1, hc2, hc3 = st.columns(3)
with hc1:
    with st.container(border=True):
        st.markdown("##### 🔍 Separates signal from noise")
        st.caption("Flags reviews that are really about delivery, refunds, or seller conduct — not your product — so your team isn't re-reading the whole catalog to find them.")
with hc2:
    with st.container(border=True):
        st.markdown("##### 📎 Evidence, not a black box")
        st.caption("Every flag names the exact sentence and the exact policy clause behind it, so a reviewer can verify it in seconds instead of trusting an opaque AI score.")
with hc3:
    with st.container(border=True):
        st.markdown("##### 🧑‍⚖️ A human always decides")
        st.caption("Nothing is deleted, reported, or confirmed automatically. The AI shortlists candidates; a person approves, edits, or rejects every single one.")

st.divider()

with st.sidebar:
    st.subheader("Your session")
    mode = st.selectbox("AI provider", ["Demo mode", "Gemini mode", "OpenAI mode"])
    pipeline_mode = "openai" if mode == "OpenAI mode" else "gemini" if mode == "Gemini mode" else "demo"

    api_key = None
    model = None
    embedding_model = None
    if pipeline_mode in ("openai", "gemini"):
        api_key = st.text_input(
            f"Your {pipeline_mode.capitalize()} API key", type="password", key="api_key_input",
            help="Used only for this browser session's requests. Never saved, logged, or sent anywhere else."
        )
        if not api_key:
            st.warning("Enter your API key above to use this mode.")
        with st.expander("Model settings (advanced)"):
            default_model = settings.gemini_model if pipeline_mode == "gemini" else settings.openai_model
            default_embedding = settings.gemini_embedding_model if pipeline_mode == "gemini" else settings.embedding_model
            model = st.text_input("Chat/completion model", value=default_model,
                help="Provider model names change over time — if you get a 404/retired-model error, try a current model name here.")
            embedding_model = st.text_input("Embedding model", value=default_embedding,
                help="Must stay the same for the lifetime of this session once you've ingested documents with it — changing it after ingesting will break retrieval for those documents.")
    else:
        st.caption("Demo mode uses keyword heuristics only — no API key needed, not suitable for real policy decisions.")

    st.divider()
    if st.button("Rebuild policy index", use_container_width=True, disabled=pipeline_mode in ("openai", "gemini") and not api_key):
        try:
            n = rebuild_policy_index(session_id=session_id, api_key=api_key,
                                      provider=pipeline_mode if pipeline_mode != "demo" else None,
                                      embedding_model=embedding_model)
            st.success(f"Rebuilt your index with {n} chunks.")
        except Exception as exc:
            st.error(f"Index rebuild failed: {exc}")
    st.caption("This session's data is private to you and not saved permanently — it won't survive a server restart.")

needs_key = pipeline_mode in ("openai", "gemini") and not api_key

st.info("**Workflow:** 1️⃣ Upload your policy/guideline documents in the Knowledge Base tab → "
        "2️⃣ Upload a review CSV in the Upload Reviews tab → 3️⃣ Check flagged cases in the Review Queue tab. "
        "New here? Start with the **ℹ️ How it Works** tab.")

tab_info, tab_kb, tab_upload, tab_queue = st.tabs(["ℹ️ How it Works", "📚 Knowledge Base", "⬆️ Upload Reviews", "🗂️ Review Queue"])

# ============================================================ How it Works tab
with tab_info:
    st.header("What this is")
    st.markdown("""
ReviewGuard AI checks customer reviews against **your own** policy/guideline documents and flags the ones
that look like they might break a rule — then a **human always makes the final call**. Nothing is removed,
reported, or auto-approved by the AI. It never promises an outcome; it just finds the cases worth a human's
time and shows exactly which sentence and which policy clause it's pointing at.

**Why this matters:** across a large catalog of reviews, most of them are fine. A small number genuinely
discuss things outside the scope of a product review (pure shipping complaints, refund disputes, spam) —
finding those by hand across thousands of reviews is slow. This tool triages that list for you.
""")

    st.subheader("Step 1 — Enter your API key")
    st.markdown("""
In the **sidebar**, pick Gemini or OpenAI mode and paste in your own API key.
- It is used only for your requests in this browser session.
- It is **never saved, logged, or shown to anyone else** — not even us. Refreshing the page clears it.
- Don't have one? Gemini has a free tier: https://aistudio.google.com/apikey
- "Demo mode" works with no key at all, using simple keyword rules — good for a quick click-through, not for real decisions.
""")

    st.subheader("Step 2 — Upload your policy documents (Knowledge Base tab)")
    st.markdown("""
Upload the actual document(s) you want reviews checked against — a community guidelines page, terms of
service, a returns policy, etc. Accepted formats: **PDF, DOCX, TXT, Markdown, HTML, or JSON**.
- A document with clear headings/sections works best — the app chunks your document by heading so it can
  cite the exact section a finding comes from.
- You can upload more than one document (e.g. a community policy *and* a terms-of-service doc together).
- Nothing here is shared with anyone else using this app — it's private to your browser session.
""")
    with open("data/reference_inputs/policies/northstar_marketplace_community_policy.md", "r", encoding="utf-8") as f:
        _sample_policy = f.read()
    st.download_button("📄 Download an example policy document (to see the expected style)",
                        data=_sample_policy, file_name="example_policy_document.md", mime="text/markdown")

    st.subheader("Step 2b — (Optional) Upload your own classification labels")
    st.markdown("""
By default, reviews are classified using a generic built-in label set (delivery, product quality, customer
service, personal data, spam, etc.) — good enough for most cases out of the box. If your content needs its
own categories (e.g. a label specific to your industry), upload a small JSON file in the Knowledge Base tab
and those labels are merged in for your session only — the built-in ones stay available too.
""")
    st.download_button("🏷️ Download a taxonomy template", data=SAMPLE_TAXONOMY_JSON,
                        file_name="taxonomy_template.json", mime="application/json")

    st.subheader("Step 3 — Upload your reviews (Upload Reviews tab)")
    st.markdown("""
Upload a CSV of the reviews you want checked. Required columns: **review_id, review_text, rating** (1-5).
Everything else (product title, platform, date, verified purchase) is optional and just carried through for
context. For 5+ reviews, turn on "batch mode" — it processes them together using far fewer AI calls.
""")
    st.download_button("📋 Download a sample review CSV", data=SAMPLE_REVIEWS_CSV,
                        file_name="sample_reviews.csv", mime="text/csv")

    st.subheader("Step 4 — Review the results (Review Queue tab)")
    st.markdown("""
Every processed review shows up as one row: what it's about, the AI's verdict, which policy clause it cites,
and the exact sentence used as evidence — so you can check the citation yourself in a few seconds rather
than re-reading the whole policy. Click a row to open it and:
- see the full evidence/citation side by side,
- ask the built-in chatbot a free-form question about your uploaded policy,
- edit the AI's classification/assessment if it's wrong,
- record your decision (approve, reject, request another look) and, afterward, track what actually happened
  if you acted on it somewhere else.

A ⚠️ flag on a row means our own automatic double-check caught something inconsistent in the AI's own answer
— it's a reason to look at that one first, not a verdict in itself.
""")

    st.warning(
        "**Please note, honestly:** this is a demo environment. Data lives only in this server's memory/disk "
        "for your session and is **not saved permanently** — a server restart clears everything. The AI's "
        "output is a first-pass flag for a human, never a confirmed violation or a guarantee of any outcome."
    )

# ============================================================ Knowledge Base tab
with tab_kb:
    st.header("Ingest source documents")
    with st.expander("Add policy, guideline, terms, or other reference documents", expanded=True):
        kb_files = st.file_uploader(
            "Upload documents", type=["pdf", "docx", "txt", "md", "html", "htm", "json", "csv"],
            accept_multiple_files=True, key="kb_documents"
        )
        c1, c2, c3 = st.columns(3)
        with c1: kb_org = st.text_input("Organization / provider (optional)")
        with c2: kb_jurisdiction = st.text_input("Jurisdiction / scope (optional)")
        with c3: kb_version = st.text_input("Document version (optional)")
        kb_effective = st.text_input("Effective date (optional)")
        kb_url = st.text_input("Source URL (optional)")
        kb_authoritative = st.checkbox("Mark source as authoritative / verified", value=False)
        if kb_files and st.button("Ingest and index documents", type="primary", disabled=needs_key):
            outcomes, errors = [], []
            for uploaded_file in kb_files:
                try:
                    suffix = Path(uploaded_file.name).suffix
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(uploaded_file.getvalue()); tmp_path = Path(tmp.name)
                    try:
                        outcomes.append(ingest_document(tmp_path, {
                            "source_name": uploaded_file.name, "organization": kb_org,
                            "jurisdiction": kb_jurisdiction, "version": kb_version,
                            "effective_date": kb_effective, "source_url": kb_url,
                            "is_authoritative": kb_authoritative, "session_id": session_id,
                        }, api_key=api_key, provider=pipeline_mode if pipeline_mode != "demo" else None,
                           embedding_model=embedding_model))
                    finally: tmp_path.unlink(missing_ok=True)
                except Exception as exc: errors.append({"file": uploaded_file.name, "error": str(exc)})
            if outcomes:
                st.success(f"Ingested {len(outcomes)} document(s), {sum(x['chunk_count'] for x in outcomes)} chunks.")
                st.dataframe(pd.DataFrame(outcomes), use_container_width=True, hide_index=True)
            if errors: st.error("Some documents could not be ingested."); st.dataframe(pd.DataFrame(errors), use_container_width=True)

        st.markdown("**Your indexed source documents**")
        sources = list_sources(session_id=session_id)
        if sources:
            st.dataframe(pd.DataFrame(sources), use_container_width=True, hide_index=True)
            source_choices = {f"{x['source_name']} · {x['source_id']}": x['source_id'] for x in sources}
            selected_source_label = st.selectbox("Remove a source from your knowledge base", list(source_choices), key="remove_kb_source")
            if st.button("Delete selected source and its chunks"):
                delete_source(source_choices[selected_source_label], session_id=session_id)
                st.success("Source and its indexed chunks deleted.")
                st.rerun()
        else:
            st.caption("No source documents ingested yet in this session.")

    st.header("Classification labels (optional)")
    with st.expander("Add your own topic/category labels", expanded=False):
        st.caption(
            "Reviews are classified using a built-in generic label set by default. Upload a JSON file here "
            "to add or override labels for your content — your labels merge with the built-in ones, nothing "
            "is replaced. See the template in the ℹ️ How it Works tab for the expected format."
        )
        if has_session_taxonomy(session_id=session_id):
            st.success(f"Custom taxonomy active for this session ({len(get_taxonomy(session_id=session_id))} labels total, including built-in ones).")
            if st.button("Remove my custom taxonomy (revert to built-in only)"):
                clear_session_taxonomy(session_id=session_id)
                st.rerun()
        taxonomy_file = st.file_uploader("Upload taxonomy JSON", type=["json"], key="taxonomy_upload")
        if taxonomy_file and st.button("Save taxonomy for this session"):
            try:
                n = save_session_taxonomy(session_id, taxonomy_file.getvalue())
                st.success(f"Saved {n} custom label(s) for this session.")
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        with st.expander("See all labels currently in effect for this session"):
            st.dataframe(pd.DataFrame(get_taxonomy(session_id=session_id)), use_container_width=True, hide_index=True)

# ============================================================ Upload Reviews tab
with tab_upload:
    st.header("Upload and process reviews")
    st.download_button("📋 Download a sample review CSV", data=SAMPLE_REVIEWS_CSV,
                        file_name="sample_reviews.csv", mime="text/csv", key="upload_tab_sample_csv")
    uploaded = st.file_uploader("Upload review CSV", type=["csv"])
    if uploaded:
        try:
            df = pd.read_csv(uploaded, dtype=str, keep_default_na=False)
            reviews, errors = load_reviews(df)
            if errors:
                st.error("Some rows need correction")
                st.dataframe(pd.DataFrame(errors), use_container_width=True)
            st.write(f"Valid reviews: **{len(reviews)}**")
            use_batch_mode = st.checkbox(
                "Process as a batch (fewer LLM calls — recommended for 5+ reviews)",
                value=len(reviews) >= 5,
                help="Groups many reviews into a few classify/assess calls instead of one call per review per step. "
                     "Trade-off: skips the per-review self-consistency re-check and past-feedback examples used in single mode."
            )
            if use_batch_mode:
                bc1, bc2 = st.columns(2)
                with bc1:
                    classify_batch_size = st.number_input("Classify batch size", min_value=1, max_value=100, value=settings.classify_batch_size)
                with bc2:
                    assess_batch_size = st.number_input("Assess batch size", min_value=1, max_value=50, value=settings.assess_batch_size)
            if reviews and st.button("Process valid reviews", type="primary", disabled=needs_key):
                pipeline = ReviewPipeline(pipeline_mode, api_key=api_key, session_id=session_id,
                                           model=model, embedding_model=embedding_model)
                failures = []
                if use_batch_mode:
                    with st.spinner(f"Processing {len(reviews)} reviews in batch mode..."):
                        try:
                            results = pipeline.run_batch(reviews, classify_batch_size=classify_batch_size, assess_batch_size=assess_batch_size)
                            for review in reviews:
                                try:
                                    save_review(review, session_id=session_id)
                                    result = results[review.review_id]
                                    result["review_id"] = review.review_id
                                    save_assessment(review.review_id, result, session_id=session_id)
                                except Exception as exc:
                                    failures.append({"review_id": review.review_id, "error": str(exc)})
                        except Exception as exc:
                            st.error(f"Batch processing failed entirely: {exc}")
                            failures = [{"review_id": r.review_id, "error": "batch run failed"} for r in reviews]
                else:
                    progress = st.progress(0)
                    for i, review in enumerate(reviews):
                        try:
                            save_review(review, session_id=session_id)
                            result = pipeline.run(review)
                            result["review_id"] = review.review_id
                            save_assessment(review.review_id, result, session_id=session_id)
                        except Exception as exc:
                            failures.append({"review_id": review.review_id, "error": str(exc)})
                        progress.progress((i + 1) / len(reviews))
                if failures:
                    st.error(f"{len(failures)} review(s) failed.")
                    st.dataframe(pd.DataFrame(failures), use_container_width=True)
                else:
                    st.success(f"Processed {len(reviews)} reviews.")
                st.rerun()
        except Exception as exc:
            st.exception(exc)

# ============================================================ Review Queue tab
with tab_queue:
    saved = list_assessments(session_id=session_id)

    sources_count = len(list_sources(session_id=session_id))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Documents indexed", sources_count)
    m2.metric("Reviews in queue", len(saved))
    m3.metric("Needing attention", sum(1 for x in saved if x["validation"] == "NEEDS_HUMAN_REVIEW"))
    m4.metric("Decided", sum(1 for x in saved if x["human_decision"] not in ("PENDING", "")))

    if not saved:
        st.info("No assessments yet. Upload and process a CSV in the Upload Reviews tab to populate the queue.")
        st.stop()

    st.caption("One row per uploaded review: classification, policy assessment, summary, and whether it's flagged for human attention or already passed automated checks. A human still decides every case either way — \"passed\" is not an auto-approval.")

    summary_rows, all_finding_rows = [], []
    for item in saved:
        case_for_export = get_case(item["review_id"], session_id=session_id)
        if not case_for_export:
            continue
        review_text_for_export = case_for_export["review"].get("review_text", "")
        summary_rows.append(make_review_summary_row(
            item["review_id"], review_text_for_export, case_for_export["ai_result"], case_for_export["human"]
        ))
        all_finding_rows.extend(make_finding_rows(item["review_id"], review_text_for_export, case_for_export["ai_result"]))

    summary_df = pd.DataFrame(summary_rows)
    # Surface cases needing attention first: failed validation and not-yet-decided cases sort to the top.
    summary_df["_pending"] = summary_df["human_decision"] == "PENDING"
    summary_df = summary_df.sort_values(by=["needs_human_review", "_pending"], ascending=[False, False]).drop(columns=["_pending"])
    needs_review_count = int(summary_df["needs_human_review"].sum())
    if needs_review_count:
        st.warning(f"{needs_review_count} of {len(summary_df)} case(s) failed an automated consistency check and need human attention — sorted to the top.")

    st.dataframe(
        summary_df[["review_id", "status_label", "primary_topic", "overall_assessment", "summary",
                    "policy_ids_and_sections_cited", "review_evidence", "matched_policy_text",
                    "human_decision", "reviewer"]],
        use_container_width=True, hide_index=True,
    )
    st.caption("review_evidence is the exact quote from the review; matched_policy_text is the actual source policy text it was checked against — compare them directly to verify the citation. Full review text and per-finding explanations are in the downloaded CSV (omitted here for table width).")

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "Download review summary CSV (one row per review)",
            data=summary_df.drop(columns=["needs_human_review"]).to_csv(index=False),
            file_name="reviewguard_review_summary.csv", mime="text/csv", disabled=not summary_rows,
        )
    with col2:
        st.download_button(
            "Download findings CSV (one row per policy citation)",
            data=pd.DataFrame(all_finding_rows).to_csv(index=False),
            file_name="reviewguard_findings.csv", mime="text/csv", disabled=not all_finding_rows,
        )

    review_ids = list(summary_df["review_id"])
    selected_id = st.selectbox("Open review case", review_ids, key="selected_review_case")
    case = get_case(selected_id, session_id=session_id)
    if not case:
        st.error("Could not load this review case.")
        st.stop()

    review = case["review"]
    ai_result = case["ai_result"]
    human = case["human"] or {}
    human_result_raw = human.get("edited_result_json")
    try:
        current_result = json.loads(human_result_raw) if human_result_raw else copy.deepcopy(ai_result)
    except Exception:
        current_result = copy.deepcopy(ai_result)

    st.subheader(f"Case: {selected_id}")
    review_text_raw = review.get("review_text", "Original review text unavailable.")

    tab_overview, tab_edit, tab_chat, tab_tracking = st.tabs(
        ["Overview & Evidence", "Edit & Decide", "💬 Ask the Policy", "Tracking & Audit"]
    )

    # -------------------------------------------------- Overview & Evidence
    with tab_overview:
        left, right = st.columns([1, 1])
        with left:
            st.markdown("**Original customer review (read-only)**")
            st.info(review_text_raw)
            st.caption(f"Product: {review.get('product_title','')} · Rating: {review.get('rating','')} · Source platform/context: {review.get('marketplace','')}")
        with right:
            st.markdown("**Original AI assessment (read-only)**")
            ai_assessment = ai_result.get("assessment", {})
            st.write(f"**Overall assessment:** {ai_assessment.get('overall_assessment', 'UNKNOWN')}")
            ai_validation = ai_result.get("validation", {})
            if ai_validation.get("status") == "NEEDS_HUMAN_REVIEW":
                st.error("Deterministic validation flagged this result — see details below.")
                for err in ai_validation.get("errors", []):
                    st.caption(f"⚠️ {err}")
            st.write(ai_assessment.get("summary", ""))

            finding_rows = make_finding_rows(selected_id, review_text_raw, ai_result)
            for i, row in enumerate(finding_rows, 1):
                if not row.get("policy_id"):
                    st.caption(row.get("explanation", "No findings."))
                    continue
                with st.container(border=True):
                    st.markdown(f"**Finding {i}: {row['finding_assessment']}** — policy `{row['policy_id']}`")
                    evidence = row["review_evidence"]
                    if evidence and evidence in review_text_raw:
                        before, _, after = review_text_raw.partition(evidence)
                        st.markdown(f"Evidence in review: {before}**:orange[{evidence}]**{after}")
                    else:
                        st.caption(f"Evidence (could not be located verbatim in the review — flag for review): \"{evidence}\"")
                    st.caption(f"Matched policy source: {row['policy_source_name']} — {row['policy_section']}")
                    with st.expander("Show matched policy text"):
                        st.write(row["matched_policy_text"] or "(policy text unavailable)")
                    st.caption(f"Why: {row['explanation']}")
            st.download_button(
                "Download this case's findings as CSV", data=pd.DataFrame(finding_rows).to_csv(index=False),
                file_name=f"{selected_id}_findings.csv", mime="text/csv", key=f"case_csv_{selected_id}"
            )

        with st.expander("Inspect retrieved knowledge-base chunks and provenance", expanded=False):
            retrieved = ai_result.get("retrieved_policies", [])
            if not retrieved:
                st.warning("No source chunks were retrieved. The assessment should remain insufficient-evidence unless other verified context is available.")
            for i, chunk in enumerate(retrieved, 1):
                st.markdown(f"**{i}. {chunk.get('source_name', 'Source document')} — {chunk.get('section', 'Document section')}**")
                st.caption(f"Chunk: {chunk.get('chunk_id', '')} · Organization: {chunk.get('organization', '')} · Jurisdiction: {chunk.get('jurisdiction', '')} · Version: {chunk.get('version', '')} · Retrieval score: {chunk.get('retrieval_score', '')}")
                if chunk.get("source_url"):
                    st.write(chunk["source_url"])
                st.write(chunk.get("text", ""))
                st.divider()

    # -------------------------------------------------- Edit & Decide
    with tab_edit:
        st.caption("Edit the AI-generated fields below. The original AI result remains preserved separately.")

        classification = current_result.setdefault("classification", {})
        assessment = current_result.setdefault("assessment", {})
        validation = current_result.setdefault("validation", {})

        topic_options = sorted(l["id"] for l in get_taxonomy(session_id=session_id))
        # Always include whatever the AI actually produced, even if outside the taxonomy list,
        # so an existing classification never silently disappears from the options.
        topic_options = sorted(set(topic_options) | set(classification.get("topics", [])))

        with st.form(f"human_edit_form_{selected_id}"):
            st.markdown("**Classification**")
            current_topics = [t for t in classification.get("topics", []) if t in topic_options]
            edited_primary = st.selectbox(
                "Primary topic",
                ["MIXED"] + topic_options,
                index=(["MIXED"] + topic_options).index(classification.get("primary_topic", "OTHER"))
                if classification.get("primary_topic", "OTHER") in (["MIXED"] + topic_options) else 0
            )
            edited_topics = st.multiselect("Topics", topic_options, default=current_topics)
            edited_rationale = st.text_area("Classification explanation", value=classification.get("rationale", ""), height=90)

            st.markdown("**Overall policy assessment**")
            assessment_options = [
                "POTENTIAL_VIOLATION", "LEGITIMATE_PRODUCT_FEEDBACK",
                "MIXED_REQUIRES_REVIEW", "INSUFFICIENT_EVIDENCE"
            ]
            old_assessment = assessment.get("overall_assessment", "INSUFFICIENT_EVIDENCE")
            edited_assessment = st.selectbox(
                "Assessment",
                assessment_options,
                index=assessment_options.index(old_assessment) if old_assessment in assessment_options else 3
            )
            edited_summary = st.text_area("Assessment summary", value=assessment.get("summary", ""), height=110)

            st.markdown("**Policy findings — edit each finding inline**")
            findings = assessment.get("findings", [])
            edited_findings = []
            if findings:
                for i, finding in enumerate(findings):
                    with st.expander(f"Finding {i+1}: {finding.get('policy_id','No policy ID')}", expanded=True):
                        policy_id = st.text_input("Policy ID (must match retrieved policy)", value=finding.get("policy_id", ""), key=f"{selected_id}_pid_{i}")
                        topic = st.text_input("Topic", value=finding.get("topic", ""), key=f"{selected_id}_topic_{i}")
                        evidence = st.text_area("Evidence excerpt (must match original review)", value=finding.get("review_evidence", ""), key=f"{selected_id}_evidence_{i}", height=70)
                        finding_statuses = ["POTENTIAL_VIOLATION", "NO_ISSUE", "UNCERTAIN"]
                        old_status = finding.get("assessment", "UNCERTAIN")
                        finding_status = st.selectbox("Finding assessment", finding_statuses,
                            index=finding_statuses.index(old_status) if old_status in finding_statuses else 2,
                            key=f"{selected_id}_status_{i}")
                        explanation = st.text_area("Explanation", value=finding.get("explanation", ""), key=f"{selected_id}_explanation_{i}", height=90)
                        edited_findings.append({
                            "policy_id": policy_id, "topic": topic, "review_evidence": evidence,
                            "assessment": finding_status, "explanation": explanation
                        })
            else:
                st.caption("No findings were produced. You can retain the insufficient-evidence assessment or request reassessment.")

            edited_report = st.text_area(
                "Editable report draft",
                value=human.get("report_text") or make_report({**current_result, "review_id": selected_id}),
                height=220
            )
            reviewer = st.text_input("Reviewer identifier (name or team ID)", value=human.get("reviewer", ""))
            decision_options = {
                "Pending": "PENDING",
                "Approve for manual consideration": "APPROVED_FOR_MANUAL_REVIEW",
                "Reject AI recommendation": "REJECTED",
                "Request AI reassessment": "REASSESSMENT_REQUESTED",
            }
            old_decision = human.get("decision", "PENDING")
            decision_labels = list(decision_options.keys())
            old_label = next((k for k,v in decision_options.items() if v == old_decision), "Pending")
            decision_label = st.radio("Human decision", decision_labels, index=decision_labels.index(old_label), horizontal=True)
            decision_reason = st.text_area("Reason for decision / edits", value=human.get("decision_reason", ""), height=80)
            save_button = st.form_submit_button("Save inline edits and human decision", type="primary")

        if save_button:
            classification["primary_topic"] = edited_primary
            classification["topics"] = edited_topics
            classification["rationale"] = edited_rationale
            assessment["overall_assessment"] = edited_assessment
            assessment["summary"] = edited_summary
            assessment["findings"] = edited_findings
            current_result["classification"] = classification
            current_result["assessment"] = assessment
            # Re-run deterministic checks against the policy chunks originally retrieved by the pipeline.
            from src.validation import validate_assessment
            current_result["validation"] = validate_assessment(
                review.get("review_text", ""), assessment, current_result.get("retrieved_policies", [])
            )
            save_human_review(
                selected_id, current_result, edited_report,
                decision_options[decision_label], decision_reason, reviewer,
                review_text=review.get("review_text", ""), organization=review.get("source_organization"),
                session_id=session_id,
            )
            st.success("Human edits, decision and audit event saved.")
            st.rerun()

    # -------------------------------------------------- Ask the Policy
    with tab_chat:
        st.caption("Ask a question about the ingested knowledge base, scoped to this case's organization/jurisdiction. Answers are grounded only in retrieved policy text.")
        chat_key = f"chat_history_{selected_id}"
        if chat_key not in st.session_state:
            st.session_state[chat_key] = []
        for turn in st.session_state[chat_key]:
            st.markdown(f"**You:** {turn['question']}")
            st.markdown(f"**Assistant:** {turn['answer']}")
            st.divider()
        question = st.text_input("Your question", key=f"chat_input_{selected_id}")
        if st.button("Ask", key=f"chat_ask_{selected_id}", disabled=needs_key) and question.strip():
            try:
                result = answer_policy_question(
                    question, mode=pipeline_mode, organization=review.get("source_organization"),
                    jurisdiction=review.get("jurisdiction"), history=st.session_state[chat_key],
                    api_key=api_key, session_id=session_id, model=model, embedding_model=embedding_model,
                )
                st.session_state[chat_key].append({"question": question, "answer": result["answer"]})
                st.rerun()
            except Exception as exc:
                st.error(f"Chatbot failed: {exc}")

    # -------------------------------------------------- Tracking & Audit
    with tab_tracking:
        st.subheader("Manual external-platform / provider case tracking")
        latest_case = get_case(selected_id, session_id=session_id)
        latest_human = latest_case["human"] or {}
        if latest_human.get("decision") != "APPROVED_FOR_MANUAL_REVIEW":
            st.warning("Approve this case for manual consideration before recording a submission.")
        else:
            st.success("Human approval recorded. Any external-platform submission must still be performed manually.")
        with st.form(f"submission_tracking_{selected_id}"):
            submission_statuses = ["NOT_SUBMITTED", "SUBMITTED_MANUALLY", "ACTION_TAKEN", "NO_ACTION", "CLOSED"]
            current_submission = latest_human.get("submission_status", "NOT_SUBMITTED")
            submission_status = st.selectbox(
                "Submission / case status", submission_statuses,
                index=submission_statuses.index(current_submission) if current_submission in submission_statuses else 0
            )
            case_reference = st.text_input("External case reference", value=latest_human.get("external_case_reference", ""))
            outcome = st.text_area("External outcome / notes", value=latest_human.get("external_outcome", ""), height=80)
            tracking_reviewer = st.text_input("Updated by", value=latest_human.get("reviewer", ""), key="tracking_reviewer")
            tracking_save = st.form_submit_button("Save case tracking")
        if tracking_save:
            if latest_human.get("decision") != "APPROVED_FOR_MANUAL_REVIEW" and submission_status != "NOT_SUBMITTED":
                st.error("Record approval before marking a case as submitted.")
            else:
                save_submission_tracking(selected_id, submission_status, case_reference, outcome, tracking_reviewer, session_id=session_id)
                st.success("Case tracking saved.")
                st.rerun()

        st.divider()
        st.subheader("Audit history")
        audit = get_case(selected_id, session_id=session_id)["audit"]
        if audit:
            st.dataframe(pd.DataFrame([{
                "Timestamp": a["created_at"],
                "Event": a["event_type"],
                "Actor": a["actor"],
                "Details": json.dumps(a["details"], ensure_ascii=False)
            } for a in audit]), use_container_width=True, hide_index=True)
        else:
            st.info("No audit events yet.")

        st.download_button(
            "Download current human-edited report",
            data=(get_case(selected_id, session_id=session_id)["human"] or {}).get("report_text", ""),
            file_name=f"{selected_id}_human_review_report.txt",
            disabled=not bool((get_case(selected_id, session_id=session_id)["human"] or {}).get("report_text"))
        )
