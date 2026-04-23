import os
import yaml
from langchain.chains import RetrievalQA
from langchain_community.chat_models import ChatOpenAI
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter

class RAGModule:
    def __init__(self, config_path="config/parameters.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.rag_config = self.config.get('rag', {})
        self.kb_path = self.config.get('data', {}).get('knowledge_base_path', 'data/research_proposal/')
        self.model_name = self.rag_config.get('model_name', 'gpt-3.5-turbo')
        self.embedding_model = self.rag_config.get('embedding_model', 'text-embedding-ada-002')
        
        # Initialize components (lazy loading can be better, but for simplicity init here)
        self.vectorstore = None
        self.qa_chain = None

    def initialize_vectorstore(self):
        """
        Load documents and create a vector store.
        Note: Requires OPENAI_API_KEY environment variable.
        """
        if not os.environ.get("OPENAI_API_KEY"):
            return "Error: OPENAI_API_KEY not found in environment variables."

        try:
            # Load documents
            loader = DirectoryLoader(self.kb_path, glob="**/*.pdf", loader_cls=PyPDFLoader)
            documents = loader.load()
            
            if not documents:
                return "No PDF documents found in knowledge base path."

            # Split text
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.rag_config.get('chunk_size', 1000),
                chunk_overlap=self.rag_config.get('chunk_overlap', 200)
            )
            texts = text_splitter.split_documents(documents)

            # Create vector store
            embeddings = OpenAIEmbeddings(model=self.embedding_model)
            self.vectorstore = Chroma.from_documents(texts, embeddings)
            
            # Create QA chain
            llm = ChatOpenAI(model_name=self.model_name, temperature=0)
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=llm,
                chain_type="stuff",
                retriever=self.vectorstore.as_retriever()
            )
            return "Vector store initialized successfully."
            
        except Exception as e:
            return f"Error initializing RAG: {e}"

    def query(self, question):
        """
        Query the RAG system.
        """
        if not self.qa_chain:
            return "RAG system not initialized. Please check API keys and documents."
        
        try:
            return self.qa_chain.run(question)
        except Exception as e:
            return f"Error processing query: {e}"
