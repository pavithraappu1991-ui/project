"""
Text chunking logic for resumes and cover letters.
"""

import re
from typing import List, Dict, Any
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken


class DocumentChunker:
    """Handles chunking of documents with appropriate strategies for each type."""
    
    def __init__(self):
        """Initialize the document chunker."""
        self.encoding = tiktoken.get_encoding("cl100k_base")
        self.resume_sections = [
            "summary", "objective", "profile", "about",
            "skills", "technical skills", "core competencies",
            "experience", "work experience", "employment",
            "projects", "key projects", "notable projects",
            "education", "certifications", "achievements"
        ]
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text using tiktoken.
        
        Args:
            text: Input text
            
        Returns:
            Number of tokens
        """
        return len(self.encoding.encode(text))
    
    def extract_skills_from_text(self, text: str) -> List[str]:
        """Extract skills from resume text using pattern matching.
        
        Args:
            text: Resume text
            
        Returns:
            List of identified skills
        """
        # Common skill patterns
        skill_patterns = [
            r'\b(?:Python|Java|JavaScript|C\+\+|C#|SQL|HTML|CSS|React|Angular|Vue|Node\.js)\b',
            r'\b(?:AWS|Azure|GCP|Docker|Kubernetes|Jenkins|Git|Linux|Windows)\b',
            r'\b(?:Machine Learning|AI|Data Science|Analytics|Statistics)\b',
            r'\b(?:Agile|Scrum|DevOps|CI/CD|REST|API|Microservices)\b'
        ]
        
        skills = []
        text_lower = text.lower()
        
        for pattern in skill_patterns:
            matches = re.findall(pattern, text, re.IGNORECASE)
            skills.extend(matches)
        
        return list(set(skills))  # Remove duplicates
    
    def extract_experience_years(self, text: str) -> str:
        """Extract experience years from resume text.
        
        Args:
            text: Resume text
            
        Returns:
            Estimated years of experience as string
        """
        # Look for experience patterns
        exp_patterns = [
            r'(\d+)\+?\s*years?\s*(?:of\s*)?experience',
            r'experience[:\s]*(\d+)\+?\s*years?',
            r'(\d+)\+?\s*years?\s*in\s*(?:software|development|engineering)'
        ]
        
        for pattern in exp_patterns:
            match = re.search(pattern, text.lower())
            if match:
                return f"{match.group(1)} years"
        
        # Count date ranges as fallback
        date_pattern = r'(?:20\d{2}|201\d|202\d)'
        dates = re.findall(date_pattern, text)
        if len(dates) >= 2:
            return f"{len(dates)//2} years"
        
        return "Entry level"
    
    def split_resume_by_sections(self, text: str) -> List[Dict[str, Any]]:
        """Split resume text by sections and create chunks.
        
        Args:
            text: Complete resume text
            
        Returns:
            List of chunk dictionaries with content and metadata
        """
        chunks = []
        text_lines = text.split('\n')
        current_section = "general"
        current_content = []
        
        for line in text_lines:
            line_stripped = line.strip().lower()
            
            # Check if this line is a section header
            section_found = False
            for section in self.resume_sections:
                if section in line_stripped and len(line_stripped) < 50:
                    # Save previous section
                    if current_content:
                        content = '\n'.join(current_content)
                        if self.count_tokens(content) > 50:  # Only save if substantial
                            chunks.append({
                                'content': content.strip(),
                                'section': current_section,
                                'token_count': self.count_tokens(content)
                            })
                    
                    # Start new section
                    current_section = section
                    current_content = [line]
                    section_found = True
                    break
            
            if not section_found:
                current_content.append(line)
        
        # Don't forget the last section
        if current_content:
            content = '\n'.join(current_content)
            if self.count_tokens(content) > 50:
                chunks.append({
                    'content': content.strip(),
                    'section': current_section,
                    'token_count': self.count_tokens(content)
                })
        
        return chunks
    
    def chunk_resume(self, document: Document) -> List[Document]:
        """Chunk a resume document by sections and job roles.
        
        Args:
            document: Resume document
            
        Returns:
            List of chunked documents with enhanced metadata
        """
        chunks = []
        text = document.page_content
        
        # First, split by sections
        section_chunks = self.split_resume_by_sections(text)
        
        # Extract global metadata
        skills = self.extract_skills_from_text(text)
        experience_years = self.extract_experience_years(text)
        
        for chunk_data in section_chunks:
            content = chunk_data['content']
            
            # If chunk is too large (>600 tokens), split further
            if chunk_data['token_count'] > 600:
                text_splitter = RecursiveCharacterTextSplitter(
                    chunk_size=500,
                    chunk_overlap=50,
                    length_function=self.count_tokens
                )
                sub_chunks = text_splitter.split_text(content)
                
                for i, sub_chunk in enumerate(sub_chunks):
                    enhanced_metadata = {
                        **document.metadata,
                        'section': chunk_data['section'],
                        'skills': skills,
                        'experience_years': experience_years,
                        'role_type': chunk_data['section'],
                        'chunk_id': f"{document.metadata.get('filename', 'unknown')}_{chunk_data['section']}_{i}"
                    }
                    
                    chunk_doc = Document(
                        page_content=sub_chunk,
                        metadata=enhanced_metadata
                    )
                    chunks.append(chunk_doc)
            else:
                enhanced_metadata = {
                    **document.metadata,
                    'section': chunk_data['section'],
                    'skills': skills,
                    'experience_years': experience_years,
                    'role_type': chunk_data['section'],
                    'chunk_id': f"{document.metadata.get('filename', 'unknown')}_{chunk_data['section']}"
                }
                
                chunk_doc = Document(
                    page_content=content,
                    metadata=enhanced_metadata
                )
                chunks.append(chunk_doc)
        
        return chunks
    
    def chunk_cover_letter(self, document: Document) -> List[Document]:
        """Chunk cover letter - typically stored as full text.
        
        Args:
            document: Cover letter document
            
        Returns:
            List containing the full document (possibly split if too large)
        """
        chunks = []
        content = document.page_content
        
        # If cover letter is reasonable size, keep as one chunk
        if self.count_tokens(content) <= 800:
            chunks.append(document)
        else:
            # Split large cover letters
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=600,
                chunk_overlap=100,
                length_function=self.count_tokens
            )
            sub_chunks = text_splitter.split_text(content)
            
            for i, sub_chunk in enumerate(sub_chunks):
                enhanced_metadata = {
                    **document.metadata,
                    'chunk_id': f"{document.metadata.get('filename', 'unknown')}_part_{i}"
                }
                
                chunk_doc = Document(
                    page_content=sub_chunk,
                    metadata=enhanced_metadata
                )
                chunks.append(chunk_doc)
        
        return chunks
    
    def chunk_documents(self, documents: Dict[str, List[Document]]) -> Dict[str, List[Document]]:
        """Chunk all documents according to their type.
        
        Args:
            documents: Dictionary with document lists by type
            
        Returns:
            Dictionary with chunked documents by type
        """
        chunked_docs = {"resumes": [], "cover_letters": []}
        
        # Chunk resumes
        for resume_doc in documents.get("resumes", []):
            resume_chunks = self.chunk_resume(resume_doc)
            chunked_docs["resumes"].extend(resume_chunks)
            print(f"Chunked resume {resume_doc.metadata.get('filename')}: {len(resume_chunks)} chunks")
        
        # Chunk cover letters
        for cover_doc in documents.get("cover_letters", []):
            cover_chunks = self.chunk_cover_letter(cover_doc)
            chunked_docs["cover_letters"].extend(cover_chunks)
            print(f"Chunked cover letter {cover_doc.metadata.get('filename')}: {len(cover_chunks)} chunks")
        
        return chunked_docs