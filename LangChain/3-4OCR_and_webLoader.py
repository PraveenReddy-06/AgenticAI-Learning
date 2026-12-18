#  for this .\.venv\Scripts\python.exe -m pip install onnxruntime

from langchain_docling import DoclingLoader
from dotenv import load_dotenv

load_dotenv()

loader=DoclingLoader(file_path="college markshhet.jpg")
docs=loader.lazy_load()

for doc in docs:
    print("Text: ",doc.page_content)
    print("Source:", doc.metadata["source"])


