from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

document=Document(page_content="""Copilot Search Branding Like Dislike A paragraph is a group of sentences—or sometimes one sentence—that develops one main idea in a clear, organized unit. 
The University of North Carolina at Chapel Hill
The University of North Carolina at Chapel Hill+1
A strong paragraph usually includes:
Topic sentence: introduces the main idea.
Supporting sentences: provide explanations, facts, examples, or details.
Concluding sentence: reinforces the idea or creates a transition.
Paragraphs should be unified around one controlling idea, coherent in logical order, and well-developed with sufficient support. Their length varies according to the topic and purpose; 
there is no universal requirement that a paragraph contain five or seven sentences.""",metadata={"source": "this is source"})

splitter = RecursiveCharacterTextSplitter(chunk_overlap=10,chunk_size=100)
chunks=splitter.split_documents([document])

for chunk in chunks:
    print(chunk)