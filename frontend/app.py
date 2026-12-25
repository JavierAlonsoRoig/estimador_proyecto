"""Public entry point: paste a transcript, get an estimate, review it when the AI service asks for a human."""

import os

import httpx
import streamlit as st

# Inside compose the AI service is reached by its service name, never by localhost
AI_SERVICE_URL = os.environ.get("AI_SERVICE_URL", "http://localhost:8000")
AI_SERVICE_TOKEN = os.environ.get("AI_SERVICE_TOKEN", "")
ESTIMATE_URL = f"{AI_SERVICE_URL}/supervisor/estimate"


def call(method: str, url: str, **kwargs) -> dict | None:
    """Call the AI service with the service token. Errors are shown on screen, never raised."""
    try:
        response = httpx.request(
            method, url, headers={"X-Service-Token": AI_SERVICE_TOKEN}, timeout=600, **kwargs
        )  # a full run takes 1-2 minutes
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        st.error(f"AI service answered {exc.response.status_code}: {exc.response.text}")
    except httpx.HTTPError as exc:
        st.error(f"Cannot reach the AI service at {AI_SERVICE_URL}: {type(exc).__name__}")
    return None


def show_estimate(estimate: dict) -> None:
    rows = [
        {
            "component": component["name"],
            "hours": component["estimated_hours"],
            "references": component["reference_count"],
            "note": "set by reviewer" if component.get("adjusted_by_human")
            else "UNBUDGETED" if component["unbudgeted"] else "",
        }
        for component in estimate["components"]
    ]
    st.dataframe(rows, hide_index=True)
    st.metric("Total", f"{estimate['total_hours']} h")


def review_form(run: dict) -> None:
    pending = run["pending_review"]
    st.warning(f"Human review needed (confidence {pending['confidence']}):")
    for reason in pending["reasons"]:
        st.write(f"- {reason}")
    show_estimate(pending["estimate"])

    calculated = {component["name"]: float(component["estimated_hours"]) for component in pending["estimate"]["components"]}
    with st.form("review"):
        action = st.radio("Decision", ["approve", "adjust", "reject"], horizontal=True)
        st.caption("Hours per component (only used with 'adjust')")
        hours = {name: st.number_input(name, min_value=0.0, value=value, step=10.0) for name, value in calculated.items()}
        note = st.text_input("Note for the record")
        if st.form_submit_button("Send decision"):
            decision = {"action": action, "note": note or None}
            if action == "adjust":
                # Send only what the reviewer changed: the rest keeps its calculated hours
                decision["hours_overrides"] = {name: value for name, value in hours.items() if value != calculated[name]}
            resumed = call("POST", f"{ESTIMATE_URL}/{run['estimation_id']}/resume", json=decision)
            if resumed:
                st.session_state.run = resumed
                st.rerun()


st.set_page_config(page_title="Estimador AI", layout="wide")
st.title("Estimador AI")

with st.sidebar:
    st.caption(f"AI service: {AI_SERVICE_URL}")
    # The paused state lives in the AI service checkpointer: any run can be reopened by its id
    estimation_id = st.text_input("Open an estimation_id")
    if st.button("Open") and estimation_id:
        found = call("GET", f"{ESTIMATE_URL}/{estimation_id.strip()}")
        if found:
            st.session_state.run = found

uploaded = st.file_uploader("Meeting transcript (.txt)", type=["txt"])
transcript = st.text_area(
    "...or paste it here", value=uploaded.getvalue().decode("utf-8") if uploaded else "", height=250
)
if st.button("Estimate", type="primary", disabled=len(transcript) < 50):
    with st.spinner("The agents are working (1-2 minutes)..."):
        started = call("POST", ESTIMATE_URL, json={"transcript": transcript})
    if started:
        st.session_state.run = started

run = st.session_state.get("run")
if run:
    st.divider()
    st.subheader(f"Estimation `{run['estimation_id']}`")
    if run["status"] == "awaiting_human_review":
        review_form(run)
    else:
        {"validated": st.success, "rejected": st.error}.get(run["status"], st.info)(f"Status: {run['status']}")
        if run["estimate"]:
            show_estimate(run["estimate"])
    with st.expander("Supervisor decisions"):
        for row in run["routing_history"]:
            st.write(f"{row['step']}. **{row['next_agent']}** [{row['source']}]: {row['reason']}")