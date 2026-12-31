"""Interface Streamlit : streamlit run app.py"""
import logging

import streamlit as st

from rag import config
from rag.embeddings import ModelError
from rag.index import Index
from rag.loader import MONTHS, CorpusError, load_passages, read_text
from rag.pipeline import UNAVAILABLE, answer

st.set_page_config(page_title="Assistant des études — Université X", layout="centered")


# --- Données ---------------------------------------------------------------

@st.cache_resource(show_spinner="Préparation de l'index des documents…", max_entries=1)
def get_index(corpus_state):
    return Index()


def corpus_state():
    """Change dès qu'un fichier du corpus est modifié."""
    files = (p for p in config.CORPUS_DIR.rglob("*") if p.is_file())
    return tuple(sorted((str(p), p.stat().st_mtime_ns) for p in files))


def ask(question):
    """Retourne la réponse, ou None après avoir affiché l'erreur."""
    try:
        index = get_index(corpus_state())
        with st.spinner("Recherche dans les documents… Cela peut prendre une minute."):
            return answer(question, index)
    except (ModelError, CorpusError) as exc:
        st.error(str(exc))
    except Exception as exc:  # message lisible à l'écran, détail dans le terminal
        st.error(f"Erreur inattendue : {exc}")
        logging.exception("Erreur pendant le traitement de la question")
    return None


# --- Mise en forme ---------------------------------------------------------

def french_date(iso):
    """« 2026-09-01 » devient « 1er septembre 2026 »."""
    year, month, day = (int(part) for part in iso.split("-"))
    return f"{'1er' if day == 1 else day} {MONTHS[month - 1]} {year}"


def sources_line(sources):
    """Une entrée par fichier, avec toutes ses sections citées."""
    files = {}
    for source in sources:
        sections = files.setdefault(source.file.split("/")[-1], [])
        if source.section not in sections:
            sections.append(source.section)
    entries = []
    for name, sections in files.items():
        label = "section" if len(sections) == 1 else "sections"
        quoted = [f"« {section} »" for section in sections]
        listed = quoted[0] if len(quoted) == 1 else ", ".join(quoted[:-1]) + " et " + quoted[-1]
        entries.append(f"{name}, {label} : {listed}")
    return " ; ".join(entries)


def show_answer(result):
    if not result.claims:
        st.warning(UNAVAILABLE)
        st.caption(result.note or "Essayez de reformuler votre question ou consultez la page Documents.")
        return

    if result.status == "partiel":
        st.info("Réponse peut-être incomplète : vérifiez les sources.")
    elif result.status == "contradiction":
        st.warning("Les documents se contredisent. Les deux versions sont présentées.")

    numbers = {s.passage_id: i for i, s in enumerate(result.sources, 1)}
    for text, ids in result.claims:
        marks = " ".join(f"\\[{numbers[i]}\\]" for i in ids)
        st.markdown(f"{text} {marks}")
    if result.note:
        st.caption(result.note)

    st.caption(f"Sources : {sources_line(result.sources)}")
    with st.expander("Voir les extraits", expanded=True):
        for i, source in enumerate(result.sources, 1):
            st.markdown(f"**\\[{i}\\] {source.title}** · {source.section}")
            for excerpt in source.excerpts:
                st.markdown(f"> {excerpt}")
            st.caption(f"Version {source.version} du {french_date(source.date)} · "
                       f"Passage {source.passage_id}")


# --- Pages -----------------------------------------------------------------

def assistant_page():
    st.subheader("Assistant des études")
    st.caption("Université X. Réponses tirées uniquement des règlements et notes de service.")

    with st.form("question_form"):
        st.text_input("Votre question", key="question", max_chars=500,
                      placeholder="Écrivez votre question, puis appuyez sur Entrée")
        sent = st.form_submit_button("Envoyer", type="primary")

    if sent:
        st.session_state.pop("result", None)
        question = st.session_state.question.strip()
        if not question:
            st.error("Saisissez une question avant d'envoyer.")
            return
        result = ask(question)
        if result:
            st.session_state.result = (question, result)

    if "result" in st.session_state:
        asked, result = st.session_state.result
        st.divider()
        st.markdown(f"**{asked}**")
        show_answer(result)


def documents_page():
    st.subheader("Documents")
    try:
        passages = load_passages(config.CORPUS_DIR)
    except CorpusError as exc:
        st.error(str(exc))
        return

    docs = {p.doc_id: p for p in passages}
    chosen = st.selectbox("Choisissez un document", list(docs), format_func=lambda d: docs[d].title)
    doc = docs[chosen]
    st.caption(f"{doc.doc_type.capitalize()} · version {doc.version} du {french_date(doc.date)}")
    st.divider()
    content = read_text(config.CORPUS_DIR / doc.file).replace("\n## ", "\n##### ")
    st.markdown(content.replace("# ", "#### ", 1))


page = st.sidebar.radio("Navigation", ["Assistant", "Documents"])
if page == "Assistant":
    assistant_page()
else:
    documents_page()