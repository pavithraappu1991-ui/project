"""
LangGraph workflow for job application generation.
"""

import time
from typing import Dict, Any, Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from .state import JobApplicationState, create_initial_state, WorkflowConfig, DEFAULT_WORKFLOW_CONFIG
from .nodes import JobApplicationNodes
from ..generation.generator import ContentGenerator
from ..retrieval.retriever import DocumentRetriever
from ..retrieval.reranker import DocumentReranker


class JobApplicationGraph:
    """LangGraph workflow for generating job applications."""
    
    def __init__(self, 
                 generator: ContentGenerator,
                 retriever: DocumentRetriever,
                 reranker: Optional[DocumentReranker] = None,
                 config: Optional[WorkflowConfig] = None):
        """Initialize the job application graph.
        
        Args:
            generator: Content generator instance
            retriever: Document retriever instance
            reranker: Optional document reranker
            config: Optional workflow configuration
        """
        self.generator = generator
        self.retriever = retriever
        self.reranker = reranker or DocumentReranker()
        self.config = config or DEFAULT_WORKFLOW_CONFIG
        
        # Initialize nodes
        self.nodes = JobApplicationNodes(generator, retriever, self.reranker)
        
        # Build the graph
        self.graph = self._build_graph()
        self.compiled_graph = None
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow.
        
        Returns:
            Constructed StateGraph
        """
        # Create the graph
        workflow = StateGraph(JobApplicationState)
        
        # Add nodes
        workflow.add_node("parse_job", self.nodes.parse_job_description)
        workflow.add_node("retrieve_docs", self.nodes.retrieve_documents)
        workflow.add_node("tailor_resume", self.nodes.tailor_resume)
        workflow.add_node("generate_cover_letter", self.nodes.generate_cover_letter)
        workflow.add_node("validate_output", self.nodes.validate_output)
        workflow.add_node("submit_application", self.nodes.submit_application)
        workflow.add_node("handle_retry", self.nodes.handle_retry)
        workflow.add_node("finalize", self.nodes.finalize_processing)
        
        # Set entry point
        workflow.set_entry_point("parse_job")
        
        # Add edges (workflow transitions)
        workflow.add_edge("parse_job", "retrieve_docs")
        workflow.add_edge("retrieve_docs", "tailor_resume") 
        workflow.add_edge("tailor_resume", "generate_cover_letter")
        
        # Conditional edge from generate_cover_letter
        workflow.add_conditional_edges(
            "generate_cover_letter",
            self._should_validate,
            {
                "validate": "validate_output",
                "submit": "submit_application"
            }
        )
        
        # Conditional edge from validate_output
        workflow.add_conditional_edges(
            "validate_output",
            self._validation_router,
            {
                "retry": "handle_retry",
                "submit": "submit_application",
                "finalize": "finalize"
            }
        )
        
        # Edge from submit to finalize
        workflow.add_edge("submit_application", "finalize")
        
        # Conditional edge from handle_retry
        workflow.add_conditional_edges(
            "handle_retry",
            self._retry_router,
            {
                "retry_generation": "tailor_resume",
                "retry_retrieval": "retrieve_docs", 
                "failed": "finalize"
            }
        )
        
        # End at finalize
        workflow.add_edge("finalize", END)
        
        return workflow
    
    def _should_validate(self, state: JobApplicationState) -> str:
        """Decide whether to validate or skip to submission.
        
        Args:
            state: Current state
            
        Returns:
            Next node name
        """
        config = state["metadata"]["config"]
        
        if config.get("enable_validation", True):
            return "validate"
        else:
            return "submit"
    
    def _validation_router(self, state: JobApplicationState) -> str:
        """Route based on validation results.
        
        Args:
            state: Current state
            
        Returns:
            Next node name
        """
        validation = state.get("validation_result", {})
        status = state.get("application_status", "")
        
        # Check if validation passed
        if (validation.get("resume_valid", False) and 
            validation.get("cover_letter_valid", False)):
            return "submit"
        
        # Check if retries are available
        config = state["metadata"]["config"]
        max_retries = config.get("max_retries", 2)
        current_retry = state.get("retry_count", 0)
        
        if current_retry < max_retries and status == "validation_failed":
            return "retry"
        else:
            return "finalize"
    
    def _retry_router(self, state: JobApplicationState) -> str:
        """Route retry attempts.
        
        Args:
            state: Current state
            
        Returns:
            Next node name
        """
        status = state.get("application_status", "")
        max_retries = state["metadata"]["config"].get("max_retries", 2)
        current_retry = state.get("retry_count", 0)
        
        # Check if we've exceeded retries
        if current_retry >= max_retries:
            return "failed"
        
        # Route based on what failed
        if status == "retrying_generation":
            return "retry_generation"
        elif status == "retrying_retrieval": 
            return "retry_retrieval"
        else:
            return "failed"
    
    def compile_graph(self, enable_checkpointing: bool = True) -> Any:
        """Compile the graph for execution.
        
        Args:
            enable_checkpointing: Whether to enable state checkpointing
            
        Returns:
            Compiled graph
        """
        if enable_checkpointing:
            # Use memory saver for checkpointing
            memory = MemorySaver()
            self.compiled_graph = self.graph.compile(checkpointer=memory)
        else:
            self.compiled_graph = self.graph.compile()
        
        return self.compiled_graph
    
    def process_job_application(self, 
                              job_description_text: str,
                              config: Optional[WorkflowConfig] = None,
                              thread_id: str = "default") -> Dict[str, Any]:
        """Process a complete job application.
        
        Args:
            job_description_text: Raw job description text
            config: Optional workflow configuration override
            thread_id: Thread ID for checkpointing
            
        Returns:
            Final application state and results
        """
        try:
            print("🚀 Starting job application generation...")
            
            # Use provided config or instance config
            final_config = config or self.config
            
            # Create initial state
            initial_state = create_initial_state(job_description_text, final_config)
            initial_state["metadata"]["start_time"] = time.time()
            
            # Compile graph if not already compiled
            if not self.compiled_graph:
                self.compile_graph()
            
            # Run the workflow
            result = self.compiled_graph.invoke(
                initial_state,
                {"configurable": {"thread_id": thread_id}}
            )
            
            print("🎉 Job application generation completed!")
            
            # Extract key results
            return {
                "success": result["application_status"] in ["submitted", "validated", "completed"],
                "status": result["application_status"], 
                "job_info": result.get("job_description", {}),
                "tailored_resume": result.get("tailored_resume", ""),
                "cover_letter": result.get("tailored_cover_letter", ""),
                "validation": result.get("validation_result", {}),
                "metadata": result.get("metadata", {}),
                "errors": result.get("errors", []),
                "full_state": result
            }
            
        except Exception as e:
            print(f"❌ Job application generation failed: {e}")
            return {
                "success": False,
                "status": "failed",
                "error": str(e),
                "job_info": {},
                "tailored_resume": "",
                "cover_letter": "",
                "validation": {},
                "metadata": {},
                "errors": [str(e)]
            }
    
    def get_graph_visualization(self) -> str:
        """Get a text representation of the graph structure.
        
        Returns:
            Graph visualization as text
        """
        return """
Job Application Generation Workflow:

[START] → parse_job
    ↓
retrieve_docs
    ↓  
tailor_resume
    ↓
generate_cover_letter
    ↓
[validate?] → validate_output → [validation_passed?]
    ↓                               ↓ (failed + retries available)
submit_application                handle_retry → [retry_generation/retry_retrieval]
    ↓                               ↓
finalize → [END]                finalize → [END]

Conditional Logic:
- Validation can be skipped if disabled in config
- Failed validation triggers retry if attempts remain
- Retries route back to generation or retrieval based on failure type
- All paths eventually lead to finalization and end
        """
    
    def get_workflow_stats(self) -> Dict[str, Any]:
        """Get statistics about the workflow configuration.
        
        Returns:
            Workflow statistics
        """
        return {
            "config": self.config,
            "nodes_count": len(self.graph.nodes),
            "edges_count": len(self.graph.edges),
            "has_reranker": self.reranker is not None,
            "retriever_stats": self.retriever.get_retriever_stats(),
            "compiled": self.compiled_graph is not None
        }


def create_job_application_graph(generator: ContentGenerator,
                                retriever: DocumentRetriever,
                                reranker: Optional[DocumentReranker] = None,
                                config: Optional[WorkflowConfig] = None) -> JobApplicationGraph:
    """Factory function for creating job application graph.
    
    Args:
        generator: Content generator instance
        retriever: Document retriever instance  
        reranker: Optional document reranker
        config: Optional workflow configuration
        
    Returns:
        Configured JobApplicationGraph instance
    """
    return JobApplicationGraph(
        generator=generator,
        retriever=retriever,
        reranker=reranker,
        config=config
    )