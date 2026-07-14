#by data source:

# from langchain_community.retrievers import ArxivRetriever

# # create the retriever
# retriever = ArxivRetriever(
#     load_max_docs=2,      # number of papers to retrieve
#     load_all_available_meta=True
# )

# # query arxiv
# docs = retriever.invoke("large language models")

# # print results
# for i, doc in enumerate(docs):
#     print(f"\nResult {i+1}")
#     print(f"Title: {doc.metadata['title']}")
#     print(f"Authors: {doc.metadata['authors']}")
#     print(f"Summary: {doc.page_content[:500]}")

from langchain_core.documents import Document
import feedparser

url = (
    "https://export.arxiv.org/api/query?"
    "search_query=all:large+language+models"
    "&start=0"
    "&max_results=2"
)

feed = feedparser.parse(url)

docs = []

for entry in feed.entries:
    docs.append(
        Document(
            page_content=entry.summary,
            metadata={
                "title": entry.title,
                "link": entry.link,
                "published": entry.published,
            },
        )
    )

print(docs[0])