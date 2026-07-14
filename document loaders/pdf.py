from langchain_community.document_loaders import PyPDFLoader

# from langchain_text_splitters import TokenTextSplitter


# data=PyPDFLoader("document loaders/GRU.pdf")
# docs=data.load()
# text_splitter = TokenTextSplitter(chunk_size=1000, chunk_overlap=10)

# chunks = text_splitter.split_documents(docs)

# print(chunks[0].page_content)

from langchain_text_splitters import RecursiveCharacterTextSplitter


data=PyPDFLoader("document loaders/GRU.pdf")
docs=data.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=10)

chunks = text_splitter.split_documents(docs)

print(chunks[0].page_content)