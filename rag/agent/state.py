"""
State definition for the LangGraph job application agent.
"""

from typing import TypedDict, List, Dict, Any, Optional
from langchain_core.documents import Document


class JobApplicationState(TypedDict):
    """State for the job application generation workflow."""
    
    # Input
    job_description_text: str  # Raw job description text
    
    # Parsed job information
    job_description: Dict[str, Any]  # Structured job description
    
    # Retrieval results
    resume_chunks: List[Document]  # Retrieved resume chunks
    cover_letter_chunks: List[Document]  # Retrieved cover letter chunks
    
    # Generated content
    tailored_resume: str  # Generated tailored resume
    tailored_cover_letter: str  # Generated cover letter
    
    # Processing metadata
    resume_queries: List[str]  # Queries used for resume retrieval
    cover_letter_queries: List[str]  # Queries used for cover letter retrieval
    
    # Validation and status
    validation_result: Dict[str, Any]  # Validation results
    application_status: str  # Processing status
    
    # Error handling
    errors: List[str]  # List of errors encountered
    retry_count: int  # Number of retries attempted
    
    # Additional metadata
    metadata: Dict[str, Any]  # Additional processing metadata


class WorkflowConfig(TypedDict):
    """Configuration for the workflow execution."""
    
    max_retries: int  # Maximum number of retries for failed operations
    enable_validation: bool  # Whether to validate generated content
    enable_reranking: bool  # Whether to rerank retrieved documents
    
    # Retrieval configuration
    max_resume_chunks: int  # Maximum resume chunks to retrieve
    max_cover_letter_chunks: int  # Maximum cover letter chunks to retrieve
    
    # Generation configuration
    temperature: float  # LLM temperature for generation
    max_tokens: int  # Maximum tokens for generation
    
    # Validation thresholds
    min_resume_length: int  # Minimum resume length in characters
    min_cover_letter_length: int  # Minimum cover letter length in characters


# Default workflow configuration
DEFAULT_WORKFLOW_CONFIG: WorkflowConfig = {
    "max_retries": 2,
    "enable_validation": True,
    "enable_reranking": True,
    "max_resume_chunks": 8,
    "max_cover_letter_chunks": 4,
    "temperature": 0.2,
    "max_tokens": 1500,
    "min_resume_length": 500,
    "min_cover_letter_length": 200
}


def create_initial_state(job_description_text: str, 
                        config: Optional[WorkflowConfig] = None) -> JobApplicationState:
    """Create initial state for the workflow.
    
    Args:
        job_description_text: Raw job description text
        config: Optional workflow configuration
        
    Returns:
        Initial JobApplicationState
    """
    return JobApplicationState(
        # Input
        job_description_text=job_description_text,
        
        # Parsed information (to be populated)
        job_description={},
        
        # Retrieval results (to be populated)
        resume_chunks=[],
        cover_letter_chunks=[],
        
        # Generated content (to be populated)
        tailored_resume="",
        tailored_cover_letter="",
        
        # Processing metadata
        resume_queries=[],
        cover_letter_queries=[],
        
        # Status and validation
        validation_result={},
        application_status="initialized",
        
        # Error handling
        errors=[],
        retry_count=0,
        
        # Additional metadata
        metadata={
            "config": config or DEFAULT_WORKFLOW_CONFIG,
            "timestamp": None,
            "processing_time": None
        }
    )


def update_state_with_error(state: JobApplicationState, 
                          error_message: str, 
                          status: str = "error") -> JobApplicationState:
    """Update state with error information.
    
    Args:
        state: Current state
        error_message: Error message to add
        status: New status
        
    Returns:
        Updated state
    """
    state["errors"].append(error_message)
    state["application_status"] = status
    return state


def is_state_valid_for_generation(state: JobApplicationState) -> bool:
    """Check if state has required data for content generation.
    
    Args:
        state: Current state
        
    Returns:
        True if state is valid for generation
    """
    return (
        bool(state.get("job_description")) and
        bool(state.get("resume_chunks")) and
        state.get("application_status") not in ["error", "failed"]
    )


def is_state_complete(state: JobApplicationState) -> bool:
    """Check if state represents a completed workflow.
    
    Args:
        state: Current state
        
    Returns:
        True if workflow is complete
    """
    return (
        bool(state.get("tailored_resume")) and
        bool(state.get("tailored_cover_letter")) and
        state.get("application_status") in ["completed", "validated"]
    )


def get_state_summary(state: JobApplicationState) -> Dict[str, Any]:
    """Get a summary of the current state.
    
    Args:
        state: Current state
        
    Returns:
        Summary dictionary
    """
    return {
        "status": state.get("application_status", "unknown"),
        "job_title": state.get("job_description", {}).get("title", "Unknown"),
        "resume_chunks_count": len(state.get("resume_chunks", [])),
        "cover_letter_chunks_count": len(state.get("cover_letter_chunks", [])),
        "has_tailored_resume": bool(state.get("tailored_resume")),
        "has_cover_letter": bool(state.get("tailored_cover_letter")),
        "validation_status": state.get("validation_result", {}).get("resume_valid", None),
        "error_count": len(state.get("errors", [])),
        "retry_count": state.get("retry_count", 0)
    }