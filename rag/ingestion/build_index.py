"""
FAISS index builder for resumes and cover letters.
"""

import os
import pickle
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
import faiss
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

from .document_loader import DocumentLoader
from .chunking import DocumentChunker


class FAISSIndexBuilder:
    """Builds and manages FAISS indexes for resumes and cover letters."""
    
    def __init__(self, 
                 index_dir: str = "rag/vectorstore/faiss_index",
                 embedding_model: str = "text-embedding-3-large"):
        """Initialize the FAISS index builder.
        
        Args:
            index_dir: Directory to store FAISS indexes
            embedding_model: OpenAI embedding model to use
        """
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        
        self.embeddings = OpenAIEmbeddings(model=embedding_model)
        
        # Index file paths
        self.resume_index_path = self.index_dir / "resume_index"
        self.cover_letter_index_path = self.index_dir / "cover_letter_index"
        
        # Metadata paths
        self.resume_metadata_path = self.index_dir / "resume_metadata.pkl"
        self.cover_letter_metadata_path = self.index_dir / "cover_letter_metadata.pkl"
    
    def create_faiss_index(self, documents: List[Document], index_type: str = "resume") -> Optional[FAISS]:
        """Create a FAISS index from documents.
        
        Args:
            documents: List of documents to index
            index_type: Type of index ("resume" or "cover_letter")
            
        Returns:
            FAISS vectorstore or None if creation fails
        """
        if not documents:
            print(f"No documents provided for {index_type} index")
            return None
        
        try:
            print(f"Creating {index_type} index from {len(documents)} documents...")
            
            # Create FAISS vectorstore directly from documents
            vectorstore = FAISS.from_documents(
                documents=documents,
                embedding=self.embeddings
            )
            
            print(f"Successfully created {index_type} index with {vectorstore.index.ntotal} vectors")
            return vectorstore
            
        except Exception as e:
            print(f"Error creating {index_type} index: {e}")
            return None
    
    def save_index(self, vectorstore: FAISS, index_type: str) -> bool:
        """Save FAISS index to disk.
        
        Args:
            vectorstore: FAISS vectorstore to save
            index_type: Type of index ("resume" or "cover_letter")
            
        Returns:
            True if saved successfully, False otherwise
        """
        try:
            if index_type == "resume":
                save_path = str(self.resume_index_path)
            elif index_type == "cover_letter":
                save_path = str(self.cover_letter_index_path)
            else:
                print(f"Unknown index type: {index_type}")
                return False
            
            vectorstore.save_local(save_path)
            print(f"Saved {index_type} index to {save_path}")
            return True
            
        except Exception as e:
            print(f"Error saving {index_type} index: {e}")
            return False
    
    def load_index(self, index_type: str) -> Optional[FAISS]:
        """Load FAISS index from disk.
        
        Args:
            index_type: Type of index to load ("resume" or "cover_letter")
            
        Returns:
            Loaded FAISS vectorstore or None if loading fails
        """
        try:
            if index_type == "resume":
                load_path = str(self.resume_index_path)
            elif index_type == "cover_letter":
                load_path = str(self.cover_letter_index_path)
            else:
                print(f"Unknown index type: {index_type}")
                return None
            
            if not Path(load_path).exists():
                print(f"Index path {load_path} does not exist")
                return None
            
            vectorstore = FAISS.load_local(
                load_path, 
                self.embeddings,
                allow_dangerous_deserialization=True
            )
            print(f"Loaded {index_type} index from {load_path}")
            return vectorstore
            
        except Exception as e:
            print(f"Error loading {index_type} index: {e}")
            return None
    
    def build_indexes_from_data(self, data_dir: str = "rag/data") -> Dict[str, Optional[FAISS]]:
        """Build both indexes from documents in data directory.
        
        Args:
            data_dir: Path to data directory
            
        Returns:
            Dictionary with resume and cover_letter FAISS indexes
        """
        # Load documents
        loader = DocumentLoader(data_dir)
        documents = loader.load_all_documents()
        
        # Chunk documents
        chunker = DocumentChunker()
        chunked_documents = chunker.chunk_documents(documents)
        
        indexes = {}
        
        # Build resume index
        if chunked_documents["resumes"]:
            resume_index = self.create_faiss_index(chunked_documents["resumes"], "resume")
            if resume_index:
                if self.save_index(resume_index, "resume"):
                    indexes["resume"] = resume_index
                else:
                    indexes["resume"] = None
            else:
                indexes["resume"] = None
        else:
            print("No resume documents found")
            indexes["resume"] = None
        
        # Build cover letter index
        if chunked_documents["cover_letters"]:
            cover_letter_index = self.create_faiss_index(chunked_documents["cover_letters"], "cover_letter")
            if cover_letter_index:
                if self.save_index(cover_letter_index, "cover_letter"):
                    indexes["cover_letter"] = cover_letter_index
                else:
                    indexes["cover_letter"] = None
            else:
                indexes["cover_letter"] = None
        else:
            print("No cover letter documents found")
            indexes["cover_letter"] = None
        
        return indexes
    
    def rebuild_indexes(self, data_dir: str = "rag/data") -> Dict[str, Optional[FAISS]]:
        """Rebuild all indexes from scratch.
        
        Args:
            data_dir: Path to data directory
            
        Returns:
            Dictionary with rebuilt indexes
        """
        print("Rebuilding all FAISS indexes...")
        return self.build_indexes_from_data(data_dir)
    
    def get_index_stats(self) -> Dict[str, Dict]:
        """Get statistics about existing indexes.
        
        Returns:
            Dictionary with stats for each index
        """
        stats = {}
        
        # Check resume index
        resume_index = self.load_index("resume")
        if resume_index:
            stats["resume"] = {
                "exists": True,
                "total_vectors": resume_index.index.ntotal,
                "dimension": resume_index.index.d
            }
        else:
            stats["resume"] = {"exists": False}
        
        # Check cover letter index
        cover_letter_index = self.load_index("cover_letter")
        if cover_letter_index:
            stats["cover_letter"] = {
                "exists": True,
                "total_vectors": cover_letter_index.index.ntotal,
                "dimension": cover_letter_index.index.d
            }
        else:
            stats["cover_letter"] = {"exists": False}
        
        return stats


def main():
    """Main function to build indexes."""
    import os
    from dotenv import load_dotenv
    
    # Load environment variables
    load_dotenv()
    
    if not os.getenv("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY not found in environment variables")
        return
    
    # Build indexes
    builder = FAISSIndexBuilder()
    indexes = builder.build_indexes_from_data()
    
    # Print results
    print("\n=== INDEX BUILD COMPLETE ===")
    for index_type, index in indexes.items():
        if index:
            print(f"✓ {index_type} index: {index.index.ntotal} vectors")
        else:
            print(f"✗ {index_type} index: Failed to build")
    
    # Print stats
    stats = builder.get_index_stats()
    print("\nIndex Statistics:")
    for index_type, stat in stats.items():
        print(f"{index_type}: {stat}")


if __name__ == "__main__":
    main()