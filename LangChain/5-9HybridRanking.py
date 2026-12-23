from vector_store import docs, store

from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder

from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers import ContextualCompressionRetriever


vector_retriever = store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 3}
)

bm25_retriever = BM25Retriever.from_documents(docs)
bm25_retriever.k = 3

hybrid_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.5, 0.5]
)

model = HuggingFaceCrossEncoder(
    model_name="cross-encoder/ms-marco-MiniLM-L6-v2"
)

reranker = CrossEncoderReranker(
    model=model,
    top_n=2
)

final_retriever = ContextualCompressionRetriever(
    base_retriever=hybrid_retriever,
    base_compressor=reranker
)

question = "Can I submit my project again after a reviewer requests changes?"

results = final_retriever.invoke(question)

for doc in results:
    print(doc.id)
    print(doc.page_content)
    print()

            #               User question

            # Vector search                        BM25
            # K = 3                               K = 3

            #             EnsembleRetriever
            #                 RRF fusion
            #                 Candidate Documents — illustrative
            #                         1.Submission
            #                         2.Revision
            #                         3.Notifications
            #                         4.Team

            #             Cross-Encoder Reranker
            #                 Score each query-document pair
            #                 Illustrative reranked results
            #                     1.Revision 8.4
            #                     2.Submission 3.2
            #                     3.Notifications 1.5
            #                     4.Team -2.1


            #             Final Documents
            #             Revision + Submission
            #             top_n = 2