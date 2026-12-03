from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import TokenTextSplitter

data = TextLoader('document loader/notes.txt')
docs = data.load()

splitter = TokenTextSplitter(
    chunk_size = 10,
    chunk_overlap = 2
)

chunks = splitter.split_documents(docs)

print(len(chunks))
print(chunks)

