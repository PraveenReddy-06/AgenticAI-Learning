from langchain_docling import DoclingLoader
from dotenv import load_dotenv

load_dotenv()

loader = DoclingLoader(file_path=["notes.md", "page.html"])

for doc in loader.lazy_load():
    print("Source:", doc.metadata["source"])
    print("Text:", doc.page_content)
    print()c: