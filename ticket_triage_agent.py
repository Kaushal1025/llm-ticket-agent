import os
import json
from typing import List, Dict, Any

import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document


load_dotenv()

# -----------------------------
# Sample knowledge base
# -----------------------------
KB_DOCS = [
    {
        "title": "Password Reset Policy",
        "content": (
            "If a user cannot log in, first verify whether they are using the correct company email. "
            "Recommend password reset using the self-service portal. If MFA is failing, advise the user "
            "to resync their authenticator app. Escalate only after two failed reset attempts."
        ),
    },
    {
        "title": "Billing Dispute Workflow",
        "content": (
            "Billing disputes should be marked high priority when they involve duplicate charges, claim delays, "
            "or premium mismatches. Support should gather account ID, invoice date, and screenshots. "
            "Route severe disputes to billing operations within one business day."
        ),
    },
    {
        "title": "Policy Document Access",
        "content": (
            "If a customer cannot access policy documents, confirm whether the document has been generated. "
            "Ask the user to refresh the portal and verify browser compatibility. If access remains blocked, "
            "open a document services ticket and include the policy number."
        ),
    },
    {
        "title": "Claims Status Delays",
        "content": (
            "Claims status delays are medium priority by default, but become high priority if the delay exceeds "
            "five business days or affects settlement. Gather claim ID, submission date, and recent status changes."
        ),
    },
    {
        "title": "CRM Sync Issue",
        "content": (
            "If account notes or customer updates are missing in the CRM, validate the upstream sync job timestamp. "
            "Retry sync if the job failed. Escalate to platform engineering when more than 10 records are affected."
        ),
    },
]

SAMPLE_TICKETS = [
    "Customer says they were charged twice for the same premium invoice and needs help today.",
    "User cannot log in after changing phones and says MFA codes are not working.",
    "Client cannot see their policy PDF in the portal even after refreshing several times.",
    "Claims manager says a claim has shown pending for 7 business days with no update.",
    "Sales rep reports account notes are missing in the CRM after last night's sync.",
]


# -----------------------------
# Helpers
# -----------------------------
def build_vectorstore() -> FAISS:
    docs = [Document(page_content=item["content"], metadata={"title": item["title"]}) for item in KB_DOCS]
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=40)
    split_docs = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.from_documents(split_docs, embeddings)


def get_llm() -> ChatOpenAI:
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)


def classify_ticket(llm: ChatOpenAI, ticket: str) -> Dict[str, Any]:
    prompt = ChatPromptTemplate.from_template(
        """
        You are an AI support operations assistant.

        Given the ticket below, classify it and return ONLY valid JSON with this exact schema:
        {{
          "issue_type": "string",
          "priority": "Low | Medium | High | Critical",
          "reason": "short explanation",
          "required_fields": ["field1", "field2"]
        }}

        Ticket:
        {ticket}
        """
    )
    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({"ticket": ticket})
    return safe_json_load(raw)


def retrieve_context(vectorstore: FAISS, ticket: str, k: int = 3) -> List[Document]:
    return vectorstore.similarity_search(ticket, k=k)


def generate_resolution(llm: ChatOpenAI, ticket: str, classification: Dict[str, Any], docs: List[Document]) -> Dict[str, Any]:
    context = "\n\n".join(
        [f"Source: {doc.metadata.get('title', 'Untitled')}\n{doc.page_content}" for doc in docs]
    )
    prompt = ChatPromptTemplate.from_template(
        """
        You are an AI workflow agent helping support teams resolve internal tickets.

        Use the ticket, classification, and retrieved knowledge base context to return ONLY valid JSON with this schema:
        {{
          "summary": "1-2 sentence summary",
          "suggested_response": "short customer-facing draft",
          "next_steps": ["step 1", "step 2", "step 3"],
          "escalate_to": "team name or None",
          "confidence": "Low | Medium | High"
        }}

        Ticket:
        {ticket}

        Classification:
        {classification}

        Retrieved Context:
        {context}
        """
    )
    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke(
        {
            "ticket": ticket,
            "classification": json.dumps(classification, indent=2),
            "context": context,
        }
    )
    return safe_json_load(raw)


def score_ticket(classification: Dict[str, Any], resolution: Dict[str, Any]) -> Dict[str, Any]:
    score = 0
    if classification.get("priority") in {"High", "Critical"}:
        score += 1
    if resolution.get("confidence") == "High":
        score += 1
    if resolution.get("escalate_to") not in {None, "None", ""}:
        score += 1

    if score == 3:
        verdict = "Strong match"
    elif score == 2:
        verdict = "Usable"
    else:
        verdict = "Needs review"

    return {"quality_check": verdict, "score": score}


def safe_json_load(text: str) -> Dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text.replace("json", "", 1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"raw_output": text, "parse_error": True}


# -----------------------------
# Streamlit UI
# -----------------------------
def main() -> None:
    st.set_page_config(page_title="LLM Ticket Triage Agent", page_icon="🤖", layout="wide")
    st.title("🤖 LLM-Powered Ticket Triage Agent")
    st.write(
        "A demo AI workflow agent that classifies support tickets, retrieves relevant knowledge, "
        "and drafts suggested responses."
    )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        st.warning("Add your OPENAI_API_KEY to a .env file before running this app.")
        st.code("OPENAI_API_KEY=your_key_here")
        st.stop()

    with st.sidebar:
        st.header("Demo Tickets")
        for idx, example in enumerate(SAMPLE_TICKETS, 1):
            st.caption(f"{idx}. {example}")

    ticket = st.text_area(
        "Enter a support ticket",
        height=160,
        placeholder="Example: Customer says they were charged twice and needs billing help today.",
    )

    if st.button("Run Agent", use_container_width=True):
        if not ticket.strip():
            st.error("Please enter a ticket.")
            st.stop()

        with st.spinner("Building workflow..."):
            vectorstore = build_vectorstore()
            llm = get_llm()
            classification = classify_ticket(llm, ticket)
            docs = retrieve_context(vectorstore, ticket)
            resolution = generate_resolution(llm, ticket, classification, docs)
            evaluation = score_ticket(classification, resolution)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("1) Classification")
            st.json(classification)

            st.subheader("2) Retrieved Knowledge")
            for doc in docs:
                with st.expander(doc.metadata.get("title", "Untitled")):
                    st.write(doc.page_content)

        with col2:
            st.subheader("3) Suggested Resolution")
            st.json(resolution)

            st.subheader("4) Lightweight Evaluation")
            st.json(evaluation)

        st.subheader("Structured Final Output")
        final_output = {
            "ticket": ticket,
            "classification": classification,
            "resolution": resolution,
            "evaluation": evaluation,
        }
        st.code(json.dumps(final_output, indent=2), language="json")


if __name__ == "__main__":
    main()
