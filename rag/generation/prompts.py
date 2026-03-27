"""
Prompt templates for resume and cover letter generation.
"""

from typing import Dict, Any
import yaml
from pathlib import Path


class PromptManager:
    """Manages and provides access to prompt templates."""
    
    def __init__(self, config_path: str = "rag/config/prompt_config.yaml"):
        """Initialize the prompt manager.
        
        Args:
            config_path: Path to prompt configuration file
        """
        self.config_path = Path(config_path)
        self.prompts = self._load_prompts()
    
    def _load_prompts(self) -> Dict[str, str]:
        """Load prompts from configuration file.
        
        Returns:
            Dictionary of prompt templates
        """
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config.get('prompts', {})
        except Exception as e:
            print(f"Error loading prompts from {self.config_path}: {e}")
            return self._get_default_prompts()
    
    def _get_default_prompts(self) -> Dict[str, str]:
        """Get default prompt templates.
        
        Returns:
            Dictionary of default prompts
        """
        return {
            "resume_optimization": """
You are an expert resume optimizer. Given a job description and relevant resume chunks, create a tailored resume that highlights the most relevant skills and experiences.

STRICT RULES:
- NEVER hallucinate or invent experience that doesn't exist in the provided chunks
- Only use information directly from the retrieved resume chunks
- Reorganize and emphasize relevant sections based on job requirements
- Keep the same factual content but optimize presentation
- Maintain professional tone and formatting

Job Description: {job_description}

Retrieved Resume Chunks: {resume_chunks}

Create a tailored resume that maximizes relevance to this job while staying truthful to the original content.
""",
            
            "cover_letter_generation": """
You are an expert cover letter writer. Generate a compelling cover letter based on the job description and candidate's resume.

REQUIREMENTS:
- Use only factual information from the provided resume
- Address specific job requirements mentioned in the description
- Show enthusiasm for the company and role
- Keep it concise (3-4 paragraphs)
- Professional business letter format

Job Description: {job_description}
Candidate Resume: {resume}
Cover Letter Templates: {cover_letter_templates}

Generate a personalized cover letter for this application.
""",
            
            "validation": """
You are a quality assurance expert. Review the tailored resume and cover letter for:

1. Factual consistency - no hallucinated information
2. Relevance to job description
3. Professional formatting
4. Grammar and spelling
5. Completeness of required sections

Job Description: {job_description}
Original Resume Chunks: {original_chunks}
Tailored Resume: {tailored_resume}
Cover Letter: {cover_letter}

Return validation result as JSON:
{{
  "resume_valid": true/false,
  "cover_letter_valid": true/false,
  "issues": ["list of specific issues if any"],
  "recommendations": ["list of recommendations"]
}}
""",
            
            "job_parsing": """
Extract structured information from this job description:

{job_description_text}

Return JSON format:
{{
  "title": "job title",
  "company": "company name", 
  "required_skills": ["skill1", "skill2"],
  "experience_required": "X years",
  "tools": ["tool1", "tool2"],
  "keywords": ["keyword1", "keyword2"],
  "responsibilities": ["resp1", "resp2"]
}}
"""
        }
    
    def get_prompt(self, prompt_name: str) -> str:
        """Get a specific prompt template.
        
        Args:
            prompt_name: Name of the prompt to retrieve
            
        Returns:
            Prompt template string
        """
        return self.prompts.get(prompt_name, "")
    
    def format_resume_optimization_prompt(self, 
                                        job_description: Dict[str, Any], 
                                        resume_chunks: list) -> str:
        """Format the resume optimization prompt.
        
        Args:
            job_description: Parsed job description
            resume_chunks: Retrieved resume chunks
            
        Returns:
            Formatted prompt string
        """
        prompt_template = self.get_prompt("resume_optimization")
        
        # Format job description
        job_desc_text = self._format_job_description(job_description)
        
        # Format resume chunks
        chunks_text = self._format_resume_chunks(resume_chunks)
        
        return prompt_template.format(
            job_description=job_desc_text,
            resume_chunks=chunks_text
        )
    
    def format_cover_letter_prompt(self, 
                                 job_description: Dict[str, Any], 
                                 resume: str,
                                 cover_letter_templates: list) -> str:
        """Format the cover letter generation prompt.
        
        Args:
            job_description: Parsed job description
            resume: Tailored resume content
            cover_letter_templates: Retrieved cover letter templates
            
        Returns:
            Formatted prompt string
        """
        prompt_template = self.get_prompt("cover_letter_generation")
        
        # Format inputs
        job_desc_text = self._format_job_description(job_description)
        templates_text = self._format_cover_letter_templates(cover_letter_templates)
        
        return prompt_template.format(
            job_description=job_desc_text,
            resume=resume,
            cover_letter_templates=templates_text
        )
    
    def format_validation_prompt(self, 
                               job_description: Dict[str, Any],
                               original_chunks: list,
                               tailored_resume: str,
                               cover_letter: str) -> str:
        """Format the validation prompt.
        
        Args:
            job_description: Parsed job description
            original_chunks: Original resume chunks
            tailored_resume: Generated tailored resume
            cover_letter: Generated cover letter
            
        Returns:
            Formatted prompt string
        """
        prompt_template = self.get_prompt("validation")
        
        job_desc_text = self._format_job_description(job_description)
        chunks_text = self._format_resume_chunks(original_chunks)
        
        return prompt_template.format(
            job_description=job_desc_text,
            original_chunks=chunks_text,
            tailored_resume=tailored_resume,
            cover_letter=cover_letter
        )
    
    def format_job_parsing_prompt(self, job_description_text: str) -> str:
        """Format the job parsing prompt.
        
        Args:
            job_description_text: Raw job description text
            
        Returns:
            Formatted prompt string
        """
        prompt_template = self.get_prompt("job_parsing")
        return prompt_template.format(job_description_text=job_description_text)
    
    def _format_job_description(self, job_description: Dict[str, Any]) -> str:
        """Format job description for prompt inclusion.
        
        Args:
            job_description: Parsed job description
            
        Returns:
            Formatted job description text
        """
        if isinstance(job_description, str):
            return job_description
        
        parts = []
        if job_description.get("title"):
            parts.append(f"Position: {job_description['title']}")
        if job_description.get("company"):
            parts.append(f"Company: {job_description['company']}")
        if job_description.get("required_skills"):
            parts.append(f"Required Skills: {', '.join(job_description['required_skills'])}")
        if job_description.get("experience_required"):
            parts.append(f"Experience Required: {job_description['experience_required']}")
        if job_description.get("responsibilities"):
            parts.append(f"Responsibilities:\n- {chr(10).join(['- ' + r for r in job_description['responsibilities']])}")
        
        return "\n".join(parts)
    
    def _format_resume_chunks(self, resume_chunks: list) -> str:
        """Format resume chunks for prompt inclusion.
        
        Args:
            resume_chunks: List of resume document chunks
            
        Returns:
            Formatted chunks text
        """
        if not resume_chunks:
            return "No relevant resume chunks found."
        
        chunks_text = []
        for i, chunk in enumerate(resume_chunks):
            content = chunk.page_content if hasattr(chunk, 'page_content') else str(chunk)
            metadata = chunk.metadata if hasattr(chunk, 'metadata') else {}
            
            chunk_header = f"=== Chunk {i+1}"
            if metadata.get('section'):
                chunk_header += f" ({metadata['section']})"
            chunk_header += " ==="
            
            chunks_text.append(chunk_header)
            chunks_text.append(content)
            chunks_text.append("")  # Empty line separator
        
        return "\n".join(chunks_text)
    
    def _format_cover_letter_templates(self, templates: list) -> str:
        """Format cover letter templates for prompt inclusion.
        
        Args:
            templates: List of cover letter template chunks
            
        Returns:
            Formatted templates text
        """
        if not templates:
            return "No cover letter templates available."
        
        templates_text = []
        for i, template in enumerate(templates):
            content = template.page_content if hasattr(template, 'page_content') else str(template)
            
            templates_text.append(f"=== Template {i+1} ===")
            templates_text.append(content)
            templates_text.append("")  # Empty line separator
        
        return "\n".join(templates_text)
    
    def get_available_prompts(self) -> list:
        """Get list of available prompt names.
        
        Returns:
            List of prompt names
        """
        return list(self.prompts.keys())
    
    def add_custom_prompt(self, name: str, template: str) -> None:
        """Add or update a custom prompt template.
        
        Args:
            name: Prompt name
            template: Prompt template string
        """
        self.prompts[name] = template
    
    def reload_prompts(self) -> None:
        """Reload prompts from configuration file."""
        self.prompts = self._load_prompts()


# Convenience function for getting prompt manager instance
_prompt_manager = None

def get_prompt_manager(config_path: str = "rag/config/prompt_config.yaml") -> PromptManager:
    """Get singleton prompt manager instance.
    
    Args:
        config_path: Path to prompt configuration
        
    Returns:
        PromptManager instance
    """
    global _prompt_manager
    if _prompt_manager is None:
        _prompt_manager = PromptManager(config_path)
    return _prompt_manager