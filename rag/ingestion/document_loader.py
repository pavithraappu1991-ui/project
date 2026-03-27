"""
Document loader for resumes (PDF) and cover letters (TXT).
"""

import os
from typing import List, Dict, Optional
from pathlib import Path
import pdfplumber
from langchain_core.documents import Document


class DocumentLoader:
    """Loads documents from the data directory."""
    
    def __init__(self, data_dir: str = "rag/data"):
        """Initialize the document loader.
        
        Args:
            data_dir: Path to the data directory containing resumes and cover letters
        """
        self.data_dir = Path(data_dir)
        self.resumes_dir = self.data_dir / "resumes"
        self.cover_letters_dir = self.data_dir / "cover_letters"
    
    def load_pdf(self, file_path: Path) -> Optional[str]:
        """Load and extract text from a PDF file.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            Extracted text or None if extraction fails
        """
        try:
            with pdfplumber.open(file_path) as pdf:
                text_content = ""
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_content += page_text + "\n"
                return text_content.strip()
        except Exception as e:
            print(f"Error loading PDF {file_path}: {e}")
            return None
    
    def load_txt(self, file_path: Path) -> Optional[str]:
        """Load text from a TXT file.
        
        Args:
            file_path: Path to the TXT file
            
        Returns:
            File content or None if reading fails
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read().strip()
        except Exception as e:
            print(f"Error loading TXT {file_path}: {e}")
            return None
    
    def load_resumes(self) -> List[Document]:
        """Load all resume PDF files from the resumes directory.
        
        Returns:
            List of Document objects with resume content and metadata
        """
        documents = []
        
        if not self.resumes_dir.exists():
            print(f"Resumes directory {self.resumes_dir} does not exist")
            return documents
        
        for pdf_file in self.resumes_dir.glob("*.pdf"):
            text_content = self.load_pdf(pdf_file)
            if text_content:
                # Extract metadata from filename or content
                metadata = {
                    "source": str(pdf_file),
                    "document_type": "resume",
                    "filename": pdf_file.name
                }
                
                document = Document(
                    page_content=text_content,
                    metadata=metadata
                )
                documents.append(document)
                print(f"Loaded resume: {pdf_file.name}")
        
        return documents
    
    def load_cover_letters(self) -> List[Document]:
        """Load all cover letter TXT files from the cover letters directory.
        
        Returns:
            List of Document objects with cover letter content and metadata
        """
        documents = []
        
        if not self.cover_letters_dir.exists():
            print(f"Cover letters directory {self.cover_letters_dir} does not exist")
            return documents
        
        for txt_file in self.cover_letters_dir.glob("*.txt"):
            text_content = self.load_txt(txt_file)
            if text_content:
                metadata = {
                    "source": str(txt_file),
                    "document_type": "cover_letter",
                    "filename": txt_file.name
                }
                
                document = Document(
                    page_content=text_content,
                    metadata=metadata
                )
                documents.append(document)
                print(f"Loaded cover letter: {txt_file.name}")
        
        return documents
    
    def load_all_documents(self) -> Dict[str, List[Document]]:
        """Load all documents from both directories.
        
        Returns:
            Dictionary with 'resumes' and 'cover_letters' keys containing respective documents
        """
        return {
            "resumes": self.load_resumes(),
            "cover_letters": self.load_cover_letters()
        }