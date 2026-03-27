"""
Document retriever using FAISS indexes.
"""

from typing import List, Dict, Optional, Any
import yaml
from pathlib import Path
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

from ..ingestion.build_index import FAISSIndexBuilder


class DocumentRetriever:
    """Retrieves relevant documents from FAISS indexes."""
    
    def __init__(self, 
                 config_path: str = "rag/config/retriever_config.yaml",
                 embedding_model: str = "text-embedding-3-large",
                 index_dir: str = "rag/vectorstore/faiss_index"):
        """Initialize the document retriever.
        
        Args:
            config_path: Path to retriever configuration file
            embedding_model: OpenAI embedding model to use
            index_dir: Directory containing FAISS indexes
        """
        self.config_path = Path(config_path)
        self.embedding_model = embedding_model
        self.index_dir = index_dir
        
        # Load configuration
        self.config = self._load_config()
        
        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        
        # Initialize FAISS builder for loading indexes
        self.index_builder = FAISSIndexBuilder(index_dir, embedding_model)
        
        # Load indexes
        self.resume_index = None
        self.cover_letter_index = None
        self._load_indexes()
    
    def _load_config(self) -> Dict[str, Any]:
        """Load retriever configuration from YAML file.
        
        Returns:
            Configuration dictionary
        """
        try:
            with open(self.config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            print(f"Error loading config from {self.config_path}: {e}")
            # Return default config
            return {
                "search_type": "mmr",
                "k": 6,
                "fetch_k": 20,
                "lambda_mult": 0.5,
                "score_threshold": 0.75
            }
    
    def _load_indexes(self) -> None:
        """Load FAISS indexes from disk."""
        self.resume_index = self.index_builder.load_index("resume")
        self.cover_letter_index = self.index_builder.load_index("cover_letter")
        
        if not self.resume_index:
            print("Warning: Resume index not loaded")
        if not self.cover_letter_index:
            print("Warning: Cover letter index not loaded")
    
    def retrieve_resume_chunks(self, query: str, **kwargs) -> List[Document]:
        """Retrieve relevant resume chunks for a query.
        
        Args:
            query: Search query
            **kwargs: Additional search parameters to override config
            
        Returns:
            List of relevant resume document chunks
        """
        if not self.resume_index:
            print("Resume index not available")
            return []
        
        return self._retrieve_from_index(self.resume_index, query, "resume", **kwargs)
    
    def retrieve_cover_letter_chunks(self, query: str, **kwargs) -> List[Document]:
        """Retrieve relevant cover letter chunks for a query.
        
        Args:
            query: Search query
            **kwargs: Additional search parameters to override config
            
        Returns:
            List of relevant cover letter document chunks
        """
        if not self.cover_letter_index:
            print("Cover letter index not available")
            return []
        
        return self._retrieve_from_index(self.cover_letter_index, query, "cover_letter", **kwargs)
    
    def _retrieve_from_index(self, index: FAISS, query: str, index_type: str, **kwargs) -> List[Document]:
        """Retrieve documents from a specific FAISS index.
        
        Args:
            index: FAISS vectorstore
            query: Search query
            index_type: Type of index ("resume" or "cover_letter")
            **kwargs: Additional search parameters
            
        Returns:
            List of relevant documents
        """
        # Merge config with kwargs
        search_params = {**self.config, **kwargs}
        
        try:
            if search_params["search_type"] == "mmr":
                # MMR search - remove conflicting kwargs
                documents = index.max_marginal_relevance_search(
                    query=query,
                    k=search_params["k"],
                    fetch_k=search_params["fetch_k"],
                    lambda_mult=search_params["lambda_mult"]
                )
            else:
                # Similarity search
                documents = index.similarity_search(
                    query=query,
                    k=search_params["k"]
                )
            
            print(f"Retrieved {len(documents)} {index_type} chunks for query: {query[:50]}...")
            return documents
            
        except Exception as e:
            print(f"Error retrieving from {index_type} index: {e}")
            return []
    
    def retrieve_with_scores(self, query: str, index_type: str, **kwargs) -> List[tuple]:
        """Retrieve documents with similarity scores.
        
        Args:
            query: Search query
            index_type: Type of index ("resume" or "cover_letter")
            **kwargs: Additional search parameters
            
        Returns:
            List of (document, score) tuples
        """
        if index_type == "resume":
            index = self.resume_index
        elif index_type == "cover_letter":
            index = self.cover_letter_index
        else:
            print(f"Unknown index type: {index_type}")
            return []
        
        if not index:
            print(f"{index_type} index not available")
            return []
        
        # Merge config with kwargs
        search_params = {**self.config, **kwargs}
        
        try:
            documents_with_scores = index.similarity_search_with_score(
                query=query,
                k=search_params["k"]
            )
            
            # Filter by score threshold if specified
            if "score_threshold" in search_params:
                threshold = search_params["score_threshold"]
                documents_with_scores = [
                    (doc, score) for doc, score in documents_with_scores 
                    if score >= threshold
                ]
            
            print(f"Retrieved {len(documents_with_scores)} {index_type} chunks with scores")
            return documents_with_scores
            
        except Exception as e:
            print(f"Error retrieving from {index_type} index with scores: {e}")
            return []
    
    def retrieve_by_metadata_filter(self, 
                                  query: str, 
                                  index_type: str, 
                                  metadata_filter: Dict[str, Any],
                                  **kwargs) -> List[Document]:
        """Retrieve documents with metadata filtering.
        
        Args:
            query: Search query
            index_type: Type of index
            metadata_filter: Metadata filter criteria
            **kwargs: Additional search parameters
            
        Returns:
            List of filtered documents
        """
        # Note: FAISS doesn't support native metadata filtering
        # We'll retrieve first, then filter by metadata
        
        if index_type == "resume":
            documents = self.retrieve_resume_chunks(query, **kwargs)
        elif index_type == "cover_letter":
            documents = self.retrieve_cover_letter_chunks(query, **kwargs)
        else:
            return []
        
        # Filter by metadata
        filtered_docs = []
        for doc in documents:
            match = True
            for key, value in metadata_filter.items():
                if key not in doc.metadata or doc.metadata[key] != value:
                    match = False
                    break
            if match:
                filtered_docs.append(doc)
        
        print(f"Filtered to {len(filtered_docs)} documents based on metadata")
        return filtered_docs
    
    def retrieve_diverse_chunks(self, 
                               queries: List[str], 
                               index_type: str,
                               max_chunks_per_query: int = 3) -> List[Document]:
        """Retrieve diverse chunks for multiple queries.
        
        Args:
            queries: List of search queries
            index_type: Type of index
            max_chunks_per_query: Maximum chunks to retrieve per query
            
        Returns:
            List of diverse document chunks
        """
        all_chunks = []
        seen_chunk_ids = set()
        
        for query in queries:
            if index_type == "resume":
                chunks = self.retrieve_resume_chunks(query, k=max_chunks_per_query)
            elif index_type == "cover_letter":
                chunks = self.retrieve_cover_letter_chunks(query, k=max_chunks_per_query)
            else:
                continue
            
            # Add unique chunks only
            for chunk in chunks:
                chunk_id = chunk.metadata.get('chunk_id', id(chunk))
                if chunk_id not in seen_chunk_ids:
                    all_chunks.append(chunk)
                    seen_chunk_ids.add(chunk_id)
        
        print(f"Retrieved {len(all_chunks)} diverse chunks for {len(queries)} queries")
        return all_chunks
    
    def get_retriever_stats(self) -> Dict[str, Any]:
        """Get statistics about loaded indexes and configuration.
        
        Returns:
            Dictionary with retriever statistics
        """
        return {
            "config": self.config,
            "resume_index_loaded": self.resume_index is not None,
            "cover_letter_index_loaded": self.cover_letter_index is not None,
            "resume_vectors": self.resume_index.index.ntotal if self.resume_index else 0,
            "cover_letter_vectors": self.cover_letter_index.index.ntotal if self.cover_letter_index else 0
        }