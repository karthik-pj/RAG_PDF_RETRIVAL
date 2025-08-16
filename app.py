from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_cohere import CohereEmbeddings
from langchain_cohere import ChatCohere
from langchain.vectorstores import Chroma
from langchain.chains import RetrievalQA

cohere_api_key="" # Enter your Cohere API key here

#Read PDF file and extract text
def pdf_reader(file_path):
    reader = PdfReader(file_path)
    contents=''
    for content in reader.pages:
        contents += content.extract_text()+ '\n'
    return contents


#Text Splitter
def text_spitter(content):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    texts = text_splitter.create_documents([content])
    return texts

#Embeddings and Chrome Vector Store
def create_vetore_db(documents, persist_directory="pdf_retrival_vector_store"):
    
    embeddings= CohereEmbeddings(
        model="embed-english-v3.0",
        cohere_api_key=cohere_api_key
    )
    vector_db = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    return vector_db
    
#Retrieval QA Chain
def retrieval_qa_chain(query,vector_db):
    llm= ChatCohere(
        model=  "command-r",
        temperature=0,
        cohere_api_key=cohere_api_key
        )
    
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        return_source_documents=True
    )
    result=qa.invoke({"query": query})
    return result['result'], result['source_documents']


file_path=r"" #Enter your PDF file path here
content= pdf_reader(file_path)
documents=text_spitter(content)

vector_db = create_vetore_db(documents)

question= "What is name of the person?"
answer, source_documents = retrieval_qa_chain(question,vector_db)

print('Question:', question)
print("Answer:", answer)