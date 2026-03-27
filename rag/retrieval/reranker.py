"""
Document reranker for improving retrieval quality.
"""

from typing import List, Tuple, Optional
import re
from langchain_core.documents import Document


class DocumentReranker:
    """Reranks retrieved documents to improve relevance."""
    
    def __init__(self):
        """Initialize the document reranker."""
        # Note: We use a simple rule-based reranker since cross-encoder models
        # might not be available. This can be extended with HuggingFace models.
        self.skill_keywords = [
            "python", "java", "javascript", "react", "angular", "vue",
            "aws", "azure", "docker", "kubernetes", "sql", "mongodb",
            "machine learning", "ai", "data science", "analytics"
        ]
        
    def calculate_keyword_relevance(self, document: Document, query: str) -> float:
        """Calculate relevance score based on keyword matching.
        
        Args:
            document: Document to score
            query: Original query
            
        Returns:
            Relevance score between 0 and 1
        """
        doc_text = document.page_content.lower()
        query_lower = query.lower()
        query_words = set(re.findall(r'\b\w+\b', query_lower))
        
        # Count matching words
        doc_words = set(re.findall(r'\b\w+\b', doc_text))
        matching_words = query_words.intersection(doc_words)
        
        # Base score from word overlap
        word_overlap_score = len(matching_words) / max(len(query_words), 1) if query_words else 0
        
        # Boost for skill keywords
        skill_boost = 0
        for skill in self.skill_keywords:
            if skill in query_lower and skill in doc_text:
                skill_boost += 0.1
        
        # Boost for metadata relevance
        metadata_boost = 0
        if hasattr(document, 'metadata') and document.metadata:
            # Boost for experience relevance
            if 'experience_years' in document.metadata:
                if 'senior' in query_lower and 'senior' in document.metadata.get('experience_years', '').lower():
                    metadata_boost += 0.2
                elif 'entry' in query_lower and 'entry' in document.metadata.get('experience_years', '').lower():
                    metadata_boost += 0.2
            
            # Boost for section relevance
            section = document.metadata.get('section', '').lower()
            if 'skill' in query_lower and 'skill' in section:
                metadata_boost += 0.15
            elif 'experience' in query_lower and 'experience' in section:
                metadata_boost += 0.15
            elif 'project' in query_lower and 'project' in section:
                metadata_boost += 0.15
        
        # Combine scores
        total_score = min(word_overlap_score + skill_boost + metadata_boost, 1.0)
        return total_score
    
    def calculate_position_penalty(self, position: int, total_docs: int) -> float:
        """Calculate penalty based on original retrieval position.
        
        Args:
            position: Original position (0-indexed)
            total_docs: Total number of documents
            
        Returns:
            Penalty factor (multiplier between 0.8 and 1.0)
        """
        # Documents retrieved earlier get slight boost
        if total_docs <= 1:
            return 1.0
        
        penalty = 1.0 - (position / total_docs) * 0.2  # Max 20% penalty
        return max(penalty, 0.8)
    
    def rerank_documents(self, 
                        documents: List[Document], 
                        query: str, 
                        top_k: Optional[int] = None) -> List[Document]:
        """Rerank documents based on relevance to query.
        
        Args:
            documents: List of retrieved documents
            query: Original search query
            top_k: Number of top documents to return (None = all)
            
        Returns:
            Reranked list of documents
        """
        if not documents:
            return documents
        
        # Calculate scores for each document
        scored_docs = []
        for i, doc in enumerate(documents):
            relevance_score = self.calculate_keyword_relevance(doc, query)
            position_penalty = self.calculate_position_penalty(i, len(documents))
            final_score = relevance_score * position_penalty
            
            scored_docs.append((doc, final_score))
        
        # Sort by score (descending)
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Extract documents
        reranked_docs = [doc for doc, score in scored_docs]
        
        # Return top_k if specified
        if top_k is not None:
            reranked_docs = reranked_docs[:top_k]
        
        print(f"Reranked {len(documents)} documents, returning top {len(reranked_docs)}")
        return reranked_docs
    
    def rerank_with_scores(self, 
                          documents_with_scores: List[Tuple[Document, float]], 
                          query: str,
                          alpha: float = 0.7) -> List[Tuple[Document, float]]:
        """Rerank documents that already have similarity scores.
        
        Args:
            documents_with_scores: List of (document, similarity_score) tuples
            query: Original search query
            alpha: Weight for similarity score vs relevance score (0-1)
            
        Returns:
            Reranked list of (document, combined_score) tuples
        """
        if not documents_with_scores:
            return documents_with_scores
        
        # Calculate combined scores
        rescored_docs = []
        for i, (doc, sim_score) in enumerate(documents_with_scores):
            relevance_score = self.calculate_keyword_relevance(doc, query)
            position_penalty = self.calculate_position_penalty(i, len(documents_with_scores))
            
            # Combine similarity and relevance scores
            combined_score = (alpha * sim_score + (1 - alpha) * relevance_score) * position_penalty
            rescored_docs.append((doc, combined_score))
        
        # Sort by combined score (descending)
        rescored_docs.sort(key=lambda x: x[1], reverse=True)
        
        print(f"Reranked {len(documents_with_scores)} documents with combined scores")
        return rescored_docs
    
    def filter_duplicates(self, documents: List[Document], 
                         similarity_threshold: float = 0.8) -> List[Document]:
        """Remove duplicate or very similar documents.
        
        Args:
            documents: List of documents to deduplicate
            similarity_threshold: Similarity threshold for considering duplicates
            
        Returns:
            Deduplicated list of documents
        """
        if not documents:
            return documents
        
        unique_docs = []
        seen_contents = []
        
        for doc in documents:
            content = doc.page_content.lower().strip()
            
            # Check similarity with existing documents
            is_duplicate = False
            for seen_content in seen_contents:
                # Simple similarity check based on content overlap
                similarity = self._calculate_content_similarity(content, seen_content)
                if similarity > similarity_threshold:
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_docs.append(doc)
                seen_contents.append(content)
        
        print(f"Filtered {len(documents)} documents to {len(unique_docs)} unique documents")
        return unique_docs
    
    def _calculate_content_similarity(self, content1: str, content2: str) -> float:
        """Calculate similarity between two text contents.
        
        Args:
            content1: First text content
            content2: Second text content
            
        Returns:
            Similarity score between 0 and 1
        """
        # Simple Jaccard similarity
        words1 = set(re.findall(r'\b\w+\b', content1.lower()))
        words2 = set(re.findall(r'\b\w+\b', content2.lower()))
        
        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0
        
        intersection = words1.intersection(words2)
        union = words1.union(words2)
        
        return len(intersection) / len(union)
    
    def boost_recent_documents(self, documents: List[Document], 
                              boost_factor: float = 0.1) -> List[Document]:
        """Boost documents that appear to be more recent.
        
        Args:
            documents: List of documents
            boost_factor: Factor to boost recent documents
            
        Returns:
            Documents with recent boost applied to metadata scores
        """
        # This is a placeholder for date-based boosting
        # In a real implementation, you would parse dates from documents
        for doc in documents:
            # Look for date patterns in content or metadata
            content = doc.page_content
            if re.search(r'202[3-6]', content):  # Recent years
                if hasattr(doc, 'metadata') and doc.metadata:
                    doc.metadata['recency_boost'] = boost_factor
        
        return documents


class PassThroughReranker:
    """Simple pass-through reranker that doesn't modify order."""
    
    def rerank_documents(self, 
                        documents: List[Document], 
                        query: str, 
                        top_k: Optional[int] = None) -> List[Document]:
        """Pass through documents without reranking.
        
        Args:
            documents: List of documents
            query: Search query (unused)
            top_k: Number of documents to return
            
        Returns:
            Original documents, optionally truncated to top_k
        """
        if top_k is not None:
            return documents[:top_k]
        return documents
    
    def rerank_with_scores(self, 
                          documents_with_scores: List[Tuple[Document, float]], 
                          query: str,
                          alpha: float = 0.7) -> List[Tuple[Document, float]]:
        """Pass through documents with scores without reranking."""
        return documents_with_scores
    
    def filter_duplicates(self, documents: List[Document], 
                         similarity_threshold: float = 0.8) -> List[Document]:
        """Pass through documents without filtering."""
        return documents