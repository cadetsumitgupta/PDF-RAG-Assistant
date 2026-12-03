from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter

spliter = CharacterTextSplitter(
    separator = '',
    chunk_size = 10,
    chunk_overlap = 1
)

data = TextLoader('document loader/chunk.txt')

docs = data.load()

chunks = spliter.split_documents(docs)

print(docs)

