from __future__ import annotations

from typing import Iterable

from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from .utils import get_env


SYSTEM_PROMPT = """You are a context-aware assistant.
Use ONLY the provided context to answer the question.
If the answer is not in the context, say you don't know.
Keep answers concise and factual."""


def build_prompt():
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "Context:\n{context}\n\nQuestion: {question}"),
        ]
    )


def format_context(documents) -> tuple[str, list[str]]:
    blocks = []
    sources = []
    for idx, doc in enumerate(documents, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page")
        chunk_id = doc.metadata.get("chunk_id")
        label = f"{source}"
        if page is not None:
            label += f" page {page}"
        if chunk_id is not None:
            label += f" chunk {chunk_id}"
        sources.append(label)
        blocks.append(f"[{idx}] {label}\n{doc.page_content}")
    return "\n\n".join(blocks), sources


def trim_history(history: Iterable, max_messages: int):
    history_list = list(history)
    if max_messages <= 0:
        return []
    return history_list[-max_messages:]


def generate_answer(question: str, llm, memory, documents):
    history_window = int(get_env("MEMORY_WINDOW", "8"))
    context, sources = format_context(documents)
    if not context:
        context = "No relevant context found."

    history = trim_history(memory.chat_memory.messages, history_window)
    prompt = build_prompt()
    messages = prompt.format_messages(
        history=history,
        context=context,
        question=question,
    )
    response = llm.invoke(messages)
    answer = response.content
    memory.chat_memory.add_user_message(question)
    memory.chat_memory.add_ai_message(answer)
    return answer, sources


def stream_answer(question: str, llm, memory, documents):
    history_window = int(get_env("MEMORY_WINDOW", "8"))
    context, sources = format_context(documents)
    if not context:
        context = "No relevant context found."

    history = trim_history(memory.chat_memory.messages, history_window)
    prompt = build_prompt()
    messages = prompt.format_messages(
        history=history,
        context=context,
        question=question,
    )
    chunks = llm.stream(messages)
    full_answer = ""
    for chunk in chunks:
        if chunk.content:
            full_answer += chunk.content
            yield chunk.content
    memory.chat_memory.add_user_message(question)
    memory.chat_memory.add_ai_message(full_answer)
    _ = sources
