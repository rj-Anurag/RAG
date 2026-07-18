from src.rag_chain import build_rag_chain

def main():
    rag_chain = build_rag_chain()
    print("Ask a question (type 'exit' to quit):")

    while True:
        question = input("> ")
        if question.strip().lower() == "exit":
            break

        response = rag_chain.invoke({"input": question})
        print("\n" + response["answer"] + "\n")

        print("Sources used:")
        for doc in response["context"]:
            print(" -", doc.metadata.get("source"), "| page:", doc.metadata.get("page"))
        print()

if __name__ == "__main__":
    main()