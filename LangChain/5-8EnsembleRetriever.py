# 1. Why do we need EnsembleRetriever?
# We currently have two independent retrievers:
# - Vector retriever: Understands semantic meaning.
# - BM25 retriever: Matches keywords using statistical ranking.
# Both produce independently ranked Documents. However, their scores are not directly comparable because they use different scoring mechanisms.

# LangChain provides EnsembleRetriever to combine their rankings using Weighted Reciprocal Rank Fusion (RRF).

from vector_store import docs
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from vector_store import store

retriever= store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":1}
)

bm25retriever=BM25Retriever.from_documents(docs)
bm25retriever.k=1

#hybrid search can return between three and six unique Documents.
# why not add two scores directly??
# BM25 and cosine similarity use different scoring mechanisms and numerical scales. 
# Directly combining their raw scores can cause one retriever to dominate the other. 
# Reciprocal Rank Fusion avoids this by combining document rank positions rather than raw relevance scores.

hybridsearch=EnsembleRetriever(
    retrievers=[bm25retriever,retriever],
    weights=[0.5,0.5]
)

question = "Can I upload a third project today?"
# 6. How does weighted RRF calculate rankings?
# The formula is:
# {RRF}(d)=\sum of i=1 to n{ w_i / (c+r_i) }
#
# Where:
# - \(w_i\) = retriever weight.
# - \(r_i(d)\) = Document's rank in that retriever.
# - \(c\) = ranking constant.
# - A Document absent from a retriever's results receives no contribution from that retriever.
# For example, if Submission ranks first in both retrievers:
# 
#   {0.5}/{60+1} + {0.5}{60+1}= 0.016393
# Notice that we use rank positions, not cosine similarity or BM25 scores.
results = hybridsearch.invoke(question)

for doc in results:
    print(doc.id)
    print(doc.page_content)
    print()

