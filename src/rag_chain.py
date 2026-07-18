from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.chains import create_retrieval_chain
from src import config

def build_rag_chain():
    # 1. Reopen the existing vector store
    embeddings = GoogleGenerativeAIEmbeddings(model=config.EMBEDDING_MODEL)
    vectorstore = Chroma(
        persist_directory=config.PERSIST_DIR,
        embedding_function=embeddings,
    )

    # 2. Turn it into a retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": config.RETRIEVAL_K},
    )

    # 3. Set up the LLM and the prompt it will use
    llm = ChatGoogleGenerativeAI(model=config.CHAT_MODEL, temperature=0)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a helpful assistant. Answer the user's question using ONLY the "
         "context below. If the answer isn't in the context, say you don't know.\n\n"
         "Context:\n{context}"),
        ("human", "{input}"),
    ])

    # 4. Wire retriever + prompt + LLM together
    document_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, document_chain)