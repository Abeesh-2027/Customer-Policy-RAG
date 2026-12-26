
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
load_dotenv()

loader = TextLoader("./data/Customer_Policy_Guide.txt")
docs = loader.load()

for doc in docs:
    doc.metadata["department"] = "customer_support"
    doc.metadata["document_type"] = "policy"
    doc.metadata["company"] = "ABC Corp"
    doc.metadata["year"] = 2026

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=250
)

splits = splitter.split_documents(docs)

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)

vector_store = Chroma(
    collection_name="customer_policy",
    embedding_function=embeddings,
    persist_directory="./chroma_langchain_db"
)

if vector_store._collection.count() == 0:
    vector_store.add_documents(splits)

retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 2,
        "fetch_k": 5
    }
)

model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    max_output_tokens=256
)

print("\n ABC Corp Policy Assistant")
print("Ask questions about customer policies.")
print("Type 'exit' to quit.\n")

while True:

    question = input("User: ")

    if question.lower() in ["exit", "quit"]:
        print("Assistant: Goodbye!")
        break

    retrieved_docs = retriever.invoke(question)

    docs_content = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    prompt = f"""
    You are a helpful assistant for question-answering tasks.

    Use ONLY the following retrieved context to answer.

    If the answer is not found in the context,
    say "I don't know."

    Context:
    {docs_content}

    Question:
    {question}

    Answer:
    """

    response = model.invoke(prompt)

    if isinstance(response.content, list):
        answer = "\n".join(
            block["text"]
            for block in response.content
            if block.get("type") == "text"
        )
    else:
        answer = response.content

    print("\nAssistant:", answer)
    print("\n" + "-" * 50)
