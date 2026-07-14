from dotenv import load_dotenv
load_dotenv()

from langchain_community.vectorstores import chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.documents import Document

docs = [
    Document(page_content="Python is widely used in Artificial Intelligence.", metadata={"source": "AI_book"}),
    Document(page_content="Pandas is used for data analysis in Python.", metadata={"source": "DataScience_book"}),
    Document(page_content="Neural networks are used in deep learning.", metadata={"source": "DL_book"}),
]

embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
vectorstore = chroma.Chroma.from_documents(
    documents=docs,
    embedding=embeddings,
    persist_directory="chroma_db" 
)

result=vectorstore.similarity_search("What is Python used for?", k=2)
for r in result:
    print(r.page_content, r.metadata)

retriver = vectorstore.as_retriever()

docs=retriver.invoke('where is data analysis used in python?')

for d in docs:
    print(d.page_content, d.metadata)