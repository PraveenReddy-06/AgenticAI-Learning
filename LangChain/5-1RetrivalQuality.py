from langchain.documents import Document
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

load_dotenv()

from langchain_core.documents import Document

docs = [
    Document(
        page_content="Students may submit up to two projects in a 24-hour period. A third submission is rejected until the limit resets.",
        metadata={
            "source": "campus_policy",
            "topic": "submission"
        },
        id="policy:submission"
    ),
    Document(
        page_content="When a reviewer requests changes, the student may revise the same project. The revised project returns to that reviewer.",
        metadata={
            "source": "campus_policy",
            "topic": "revision"
        },
        id="policy:revision"
    ),
    Document(
        page_content="Draft projects are visible only to their authors. Accepted projects appear in the public project gallery.",
        metadata={
            "source": "campus_policy",
            "topic": "visibility"
        },
        id="policy:visibility"
    ),
    Document(
        page_content="Reviewers aim to respond to a submitted project within three working days. This is a target, not a guarantee.",
        metadata={
            "source": "campus_policy",
            "topic": "review-time"
        },
        id="policy:review-time"
    ),
    Document(
        page_content="A project team may have at most four students. The team leader submits the project on behalf of the team.",
        metadata={
            "source": "campus_policy",
            "topic": "team"
        },
        id="policy:team"
    ),
    Document(
        page_content="Students receive an email when their project is accepted or when a reviewer requests changes.",
        metadata={
            "source": "campus_policy",
            "topic": "notifications"
        },
        id="policy:notifications"
    )
]

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
store=InMemoryStore(embeddings)

questions = [
    "Can I upload a third project today?",
    "Who reviews my project after I make the requested edits?",
    "Can everyone see an unfinished project?",
    "How many people can join one project team?",
    "Will I get an email if changes are requested?",
    "What is the fee for submitting a project?"
]

for question in questions:
    retrived = store.similarity_search(query,k=1)
    print(question)
    print(retived.page_content)
    print(retrived.metadata["source"])
    print(retrived.id)
    print()

