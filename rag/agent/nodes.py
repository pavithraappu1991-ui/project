"""
Workflow nodes for the LangGraph job application agent.
"""

import time
from typing import Dict, Any
from langchain_core.documents import Document

from .state import JobApplicationState, update_state_with_error, WorkflowConfig
from ..generation.generator import ContentGenerator
from ..retrieval.retriever import DocumentRetriever
from ..retrieval.reranker import DocumentReranker


class JobApplicationNodes:
    """Collection of workflow nodes for job application generation."""
    
    def __init__(self, 
                 generator: ContentGenerator,
                 retriever: DocumentRetriever,
                 reranker: DocumentReranker = None):
        """Initialize the workflow nodes.
        
        Args:
            generator: Content generator instance
            retriever: Document retriever instance
            reranker: Optional document reranker
        """
        self.generator = generator
        self.retriever = retriever
        self.reranker = reranker or DocumentReranker()
    
    def parse_job_description(self, state: JobApplicationState) -> JobApplicationState:
        """Parse raw job description into structured format.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with parsed job description
        """
        try:
            print("📋 Parsing job description...")
            
            job_text = state["job_description_text"]
            if not job_text or not job_text.strip():
                return update_state_with_error(
                    state, 
                    "Job description text is empty", 
                    "error"
                )
            
            # Parse job description
            parsed_job = self.generator.parse_job_description(job_text)
            
            # Update state
            state["job_description"] = parsed_job
            state["application_status"] = "job_parsed"
            
            print(f"✓ Parsed job: {parsed_job.get('title', 'Unknown')} at {parsed_job.get('company', 'Unknown')}")
            
        except Exception as e:
            return update_state_with_error(
                state, 
                f"Job parsing failed: {str(e)}", 
                "error"
            )
        
        return state
    
    def retrieve_documents(self, state: JobApplicationState) -> JobApplicationState:
        """Retrieve relevant resume and cover letter documents.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with retrieved documents
        """
        try:
            print("🔍 Retrieving relevant documents...")
            
            job_description = state["job_description"]
            if not job_description:
                return update_state_with_error(
                    state,
                    "No parsed job description available",
                    "error"
                )
            
            config = state["metadata"]["config"]
            
            # Generate retrieval queries
            resume_queries = self.generator.generate_resume_queries(job_description)
            cover_queries = self.generator.generate_cover_queries(job_description)
            
            # Store queries in state
            state["resume_queries"] = resume_queries
            state["cover_letter_queries"] = cover_queries
            
            # Retrieve resume chunks
            resume_chunks = self.retriever.retrieve_diverse_chunks(
                resume_queries,
                "resume",
                max_chunks_per_query=config["max_resume_chunks"] // len(resume_queries) if resume_queries else 3
            )
            
            # Retrieve cover letter chunks
            cover_letter_chunks = self.retriever.retrieve_diverse_chunks(
                cover_queries,
                "cover_letter", 
                max_chunks_per_query=config["max_cover_letter_chunks"] // len(cover_queries) if cover_queries else 2
            )
            
            # Apply reranking if enabled
            if config.get("enable_reranking") and self.reranker:
                # Rerank resume chunks
                if resume_chunks:
                    combined_query = " ".join(resume_queries[:3])  # Use top 3 queries
                    resume_chunks = self.reranker.rerank_documents(
                        resume_chunks, 
                        combined_query,
                        top_k=config["max_resume_chunks"]
                    )
                
                # Rerank cover letter chunks  
                if cover_letter_chunks:
                    combined_query = " ".join(cover_queries[:2])  # Use top 2 queries
                    cover_letter_chunks = self.reranker.rerank_documents(
                        cover_letter_chunks,
                        combined_query,
                        top_k=config["max_cover_letter_chunks"]
                    )
            
            # Update state
            state["resume_chunks"] = resume_chunks
            state["cover_letter_chunks"] = cover_letter_chunks
            state["application_status"] = "documents_retrieved"
            
            print(f"✓ Retrieved {len(resume_chunks)} resume chunks and {len(cover_letter_chunks)} cover letter chunks")
            
        except Exception as e:
            return update_state_with_error(
                state,
                f"Document retrieval failed: {str(e)}",
                "error"
            )
        
        return state
    
    def tailor_resume(self, state: JobApplicationState) -> JobApplicationState:
        """Generate tailored resume based on job and retrieved chunks.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with tailored resume
        """
        try:
            print("📝 Generating tailored resume...")
            
            job_description = state["job_description"]
            resume_chunks = state["resume_chunks"]
            
            if not job_description:
                return update_state_with_error(
                    state,
                    "No job description for resume tailoring",
                    "error"
                )
            
            if not resume_chunks:
                return update_state_with_error(
                    state,
                    "No resume chunks available for tailoring",
                    "error"
                )
            
            # Generate tailored resume
            tailored_resume = self.generator.tailor_resume(job_description, resume_chunks)
            
            if not tailored_resume or tailored_resume.startswith("Error:"):
                return update_state_with_error(
                    state,
                    "Resume generation failed",
                    "error"
                )
            
            # Check minimum length
            config = state["metadata"]["config"]
            if len(tailored_resume) < config.get("min_resume_length", 500):
                print(f"⚠️ Resume is short ({len(tailored_resume)} chars), but proceeding...")
            
            # Update state
            state["tailored_resume"] = tailored_resume
            state["application_status"] = "resume_generated"
            
            print(f"✓ Generated tailored resume ({len(tailored_resume)} characters)")
            
        except Exception as e:
            return update_state_with_error(
                state,
                f"Resume generation failed: {str(e)}",
                "error"
            )
        
        return state
    
    def generate_cover_letter(self, state: JobApplicationState) -> JobApplicationState:
        """Generate cover letter based on job, resume, and templates.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with cover letter
        """
        try:
            print("💌 Generating cover letter...")
            
            job_description = state["job_description"]
            tailored_resume = state["tailored_resume"]
            cover_letter_chunks = state["cover_letter_chunks"]
            
            if not job_description or not tailored_resume:
                return update_state_with_error(
                    state,
                    "Missing job description or tailored resume for cover letter generation",
                    "error"
                )
            
            # Generate cover letter
            cover_letter = self.generator.generate_cover_letter(
                job_description,
                tailored_resume,
                cover_letter_chunks
            )
            
            if not cover_letter or cover_letter.startswith("Error:"):
                return update_state_with_error(
                    state,
                    "Cover letter generation failed",
                    "error"
                )
            
            # Check minimum length
            config = state["metadata"]["config"]
            if len(cover_letter) < config.get("min_cover_letter_length", 200):
                print(f"⚠️ Cover letter is short ({len(cover_letter)} chars), but proceeding...")
            
            # Update state
            state["tailored_cover_letter"] = cover_letter
            state["application_status"] = "cover_letter_generated"
            
            print(f"✓ Generated cover letter ({len(cover_letter)} characters)")
            
        except Exception as e:
            return update_state_with_error(
                state,
                f"Cover letter generation failed: {str(e)}",
                "error"
            )
        
        return state
    
    def validate_output(self, state: JobApplicationState) -> JobApplicationState:
        """Validate the generated resume and cover letter.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with validation results
        """
        try:
            print("✅ Validating generated content...")
            
            config = state["metadata"]["config"]
            
            # Skip validation if disabled
            if not config.get("enable_validation", True):
                state["validation_result"] = {
                    "resume_valid": True,
                    "cover_letter_valid": True,
                    "issues": [],
                    "recommendations": ["Validation disabled"]
                }
                state["application_status"] = "completed"
                return state
            
            job_description = state["job_description"]
            original_chunks = state["resume_chunks"]
            tailored_resume = state["tailored_resume"]
            tailored_cover_letter = state["tailored_cover_letter"]
            
            if not all([job_description, tailored_resume, tailored_cover_letter]):
                return update_state_with_error(
                    state,
                    "Missing content for validation",
                    "error"
                )
            
            # Validate content
            validation_result = self.generator.validate_output(
                job_description,
                original_chunks,
                tailored_resume,
                tailored_cover_letter
            )
            
            # Update state
            state["validation_result"] = validation_result
            
            # Determine final status
            if (validation_result.get("resume_valid", False) and 
                validation_result.get("cover_letter_valid", False)):
                state["application_status"] = "validated"
                print("✓ Content validation passed")
            else:
                state["application_status"] = "validation_failed"
                issues = validation_result.get("issues", [])
                print(f"⚠️ Validation issues found: {', '.join(issues[:3])}")
            
        except Exception as e:
            return update_state_with_error(
                state,
                f"Validation failed: {str(e)}",
                "error"
            )
        
        return state
    
    def submit_application(self, state: JobApplicationState) -> JobApplicationState:
        """Mock application submission.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with submission status
        """
        try:
            print("📤 Submitting application (mock)...")
            
            # Mock submission logic
            time.sleep(1)  # Simulate processing time
            
            # Check if content exists
            if not state.get("tailored_resume") or not state.get("tailored_cover_letter"):
                return update_state_with_error(
                    state,
                    "Cannot submit: missing resume or cover letter",
                    "submission_failed"
                )
            
            # Mock submission success
            state["application_status"] = "submitted"
            
            # Add submission metadata
            if "metadata" not in state:
                state["metadata"] = {}
            
            state["metadata"]["submission_time"] = time.time()
            state["metadata"]["submission_id"] = f"APP_{int(time.time())}"
            
            print("✓ Application submitted successfully (mock)")
            
        except Exception as e:
            return update_state_with_error(
                state,
                f"Application submission failed: {str(e)}",
                "submission_failed"
            )
        
        return state
    
    def handle_retry(self, state: JobApplicationState) -> JobApplicationState:
        """Handle retry logic for failed operations.
        
        Args:
            state: Current workflow state
            
        Returns:
            Updated state with retry handling
        """
        try:
            print("🔄 Handling retry...")
            
            config = state["metadata"]["config"]
            max_retries = config.get("max_retries", 2)
            current_retry = state.get("retry_count", 0)
            
            if current_retry >= max_retries:
                return update_state_with_error(
                    state,
                    f"Maximum retries ({max_retries}) exceeded",
                    "failed"
                )
            
            # Increment retry count
            state["retry_count"] = current_retry + 1
            
            # Reset status for retry
            if state["application_status"] in ["validation_failed"]:
                state["application_status"] = "retrying_generation"
            elif state["application_status"] in ["error"]:
                state["application_status"] = "retrying_retrieval"
            
            print(f"↻ Retry {state['retry_count']}/{max_retries}")
            
        except Exception as e:
            return update_state_with_error(
                state,
                f"Retry handling failed: {str(e)}",
                "failed"
            )
        
        return state
    
    def finalize_processing(self, state: JobApplicationState) -> JobApplicationState:
        """Finalize processing and add metadata.
        
        Args:
            state: Current workflow state
            
        Returns:
            Finalized state
        """
        try:
            print("🏁 Finalizing processing...")
            
            # Add final metadata
            state["metadata"]["timestamp"] = time.time()
            
            # Calculate processing time if start time was recorded
            if "start_time" in state["metadata"]:
                processing_time = time.time() - state["metadata"]["start_time"]
                state["metadata"]["processing_time"] = processing_time
                print(f"⏱️ Total processing time: {processing_time:.2f}s")
            
            # Set final status if not already set
            if state["application_status"] not in ["submitted", "validated", "failed"]:
                if state.get("tailored_resume") and state.get("tailored_cover_letter"):
                    state["application_status"] = "completed"
                else:
                    state["application_status"] = "incomplete"
            
            print(f"🎯 Final status: {state['application_status']}")
            
        except Exception as e:
            print(f"Warning: Finalization error: {e}")
        
        return state