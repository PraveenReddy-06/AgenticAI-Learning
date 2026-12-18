from langchain_docling import DoclingLoader
from dotenv import load_dotenv

load_dotenv()

loader=DoclingLoader(file_path="Bobburi_Naveen.pdf")
documents=loader.lazy_load()

print(type(documents))

for index, doc in enumerate(documents):
    print(index, len(doc.page_content), doc.metadata["source"])

# # Stage 2.1: load() versus lazy_load()
# Feature	        loader.load()	                                        loader.lazy_load()
# Execution	Eager — processes all files/pages 
                    # before returning	                                    Lazy — processes one Document at a time
# Return Type	    list[Document]	                                        Iterator[Document] (generator)
# Memory Usage	    Higher (holds all parsed chunks/docs in RAM at once)	Low (only keeps the current document in RAM)
# Best For	Small batches, quick scripts, or when you need len(docs) / random indexing	Large PDFs, big folders, or streaming directly into a vector DB (like ChromaDB)


