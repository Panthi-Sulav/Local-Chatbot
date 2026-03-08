from ollama import Client
import json
import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
import os

client = chromadb.PersistentClient()
#remote_client = Client(host=f"http://172.16.8.170:11434")
remote_client = Client(host=f"http://localhost:11434")

collection = client.get_or_create_collection(name="articles_demo")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200, chunk_overlap=20, separators=["."]
)

with open ("counter.txt", "r") as f:
    counter = int(f.read().strip())

# if not os.path.exists("chroma"):
print("Reading article2.jsonl and generating embeddings...")
with open("article2.jsonl", "r") as f:
    for i, line in enumerate(f):
        if i<counter:
            print("Skipping already processed article:", i)
            continue
        article = json.loads(line)
        content = article["content"]
        sentences = text_splitter.split_text(content)
        #print("Here 1")

        for each_sentence in sentences:

            response = remote_client.embed(model="nomic-embed-text", input=f"search_document: {each_sentence}")
            embedding = response["embeddings"][0]
            #print("Here 2")

            collection.add(
                ids=[f"article_{i}"],
                embeddings=[embedding],
                documents=[each_sentence],
                metadatas=[{"title": article["title"]}],
            )
        counter += 1

print("Database built successfully!")
with open("counter.txt", "w") as f:
    f.write(str(counter))


# query = "what are different problems provinces of nepal are facing?"
# query = "are there any predicted hindrance for upcoming election?"
# Will flights be allowed on election day?

while True:
    print("--------------------------------------------")
    query = input("How may i help you?\n")
    if query == "bye":
        print("Good bye!")
        break

    query_embed = remote_client.embed(model="nomic-embed-text", input=f"query: {query}")["embeddings"][0]
    results = collection.query(query_embeddings=[query_embed], n_results=1)
    # print(f"\nQuestion: {query}")
    # print(f'\n Title : {results["metadatas"][0][0]["title"]} \n {results["documents"][0][0]} ')

    context='\n'.join(results["documents"][0])  # Combine all retrieved documents into a single context string
    prompt = f"""You are a helpful assistant. Answer the question based on the context provided. Use the information in the context to form your answer. If context does not have enough information just say "I don't know"

    Context: {context}

    Question: {query}

    Answer:"""
    response = remote_client.generate(
            model="qwen2.5:3b", #model="qwen3:4b-q4_K_M",
            prompt=prompt,
            options={
                "temperature": 0.1
            }
        )

    #print(prompt)
    answer = response['response']
    print("--------------------------------------------")
    print(answer)
