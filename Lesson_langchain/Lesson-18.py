
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0
)

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vectorstore = Chroma(
    collection_name="long_term_memory",
    embedding_function=embeddings,
    persist_directory="./chroma_memory"
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)


def save_memory(memory):
    document = Document(
        page_content=memory,
        metadata={"type": "user_memory"}
    )

    vectorstore.add_documents([document])

    print("Memory saved successfully!")


def retrieve_memory(query):
    documents = retriever.invoke(query)

    return "\n".join(
        document.page_content
        for document in documents
    )


prompt = ChatPromptTemplate.from_messages([
    ("system", """
    You are a helpful AI assistant.

    Relevant long-term memories:
    {memory}

    Use these memories when answering.
    If the information is unavailable, do not invent it.
    """),
    ("human", "{question}")
])

chain = prompt | llm


while True:
    print("\n1. Save Memory")
    print("2. Ask Question")
    print("3. Exit")

    choice = input("\nEnter choice: ")

    if choice == "1":

        memory = input("Enter memory: ")

        save_memory(memory)

    elif choice == "2":

        question = input("Enter question: ")

        memory = retrieve_memory(question)

        response = chain.invoke({
            "memory": memory,
            "question": question
        })

        print("\nAI:", response.content)

    elif choice == "3":
        break

    else:
        print("Invalid choice")
