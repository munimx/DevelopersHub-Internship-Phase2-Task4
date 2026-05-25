from langchain.memory import ConversationBufferMemory


def build_memory():
    return ConversationBufferMemory(return_messages=True)
