import json

import streamlit as st

from guards import guard

from rag import (
    build_store,
    answer_question
)

from mock_llm import (
    FALLBACK,
    REFUSAL
)


st.set_page_config(
    page_title="Airtel Care Desk",
    page_icon="📞",
    layout="centered"
)


# ==================================================
# CACHE RETRIEVAL RESOURCES
# ==================================================

@st.cache_resource
def load_resources():

    store = build_store()

    with open(
        "outputs/rag_choice.json",
        encoding="utf-8"
    ) as file:

        config = json.load(file)

    return store, config


store, config = load_resources()


# ==================================================
# SESSION STATE
# ==================================================

if "history" not in st.session_state:

    st.session_state.history = []


# ==================================================
# MAIN INTERFACE
# ==================================================

st.title("Airtel Care and Retention Desk")

st.caption(
    "Offline grounded telecom care assistant"
)

question = st.text_input(
    "Ask the care desk",
    key="question"
)

if st.button(
    "Ask",
    key="ask"
):

    decision = guard(question)

    if decision != "allow":

        outcome = f"Blocked: {decision}"

        st.warning(outcome)

    else:

        outcome = answer_question(
            question,
            store,
            strategy=config["strategy"],
            k=config["k"],
            threshold=config["threshold"]
        )

        if outcome in [
            FALLBACK,
            REFUSAL
        ]:

            st.error(outcome)

        else:

            st.success(outcome)

    st.session_state.history.append({
        "question": question,
        "outcome": outcome
    })


# ==================================================
# SIDEBAR HISTORY
# ==================================================

st.sidebar.title(
    "Conversation History"
)

for index, item in enumerate(
    st.session_state.history,
    start=1
):

    st.sidebar.markdown(
        f"**Question {index}:**"
    )

    st.sidebar.markdown(
        item["question"]
    )

    st.sidebar.markdown(
        "**Outcome:**"
    )

    st.sidebar.markdown(
        item["outcome"]
    )

    st.sidebar.divider()