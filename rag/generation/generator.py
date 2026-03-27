"""
Content generator for resumes and cover letters.
"""

import json
from typing import Dict, List, Any, Optional, Tuple
import yaml
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from .prompts import PromptManager
from ..retrieval.retriever import DocumentRetriever


class ContentGenerator:
    """Generates tailored resumes and cover letters using LLM."""
    
    def __init__(self, 
                 model_config_path: str = "rag/config/model_config.yaml",
                 prompt_config_path: str = "rag/config/prompt_config.yaml"):
        """Initialize the content generator.
        
        Args:
            model_config_path: Path to model configuration
            prompt_config_path: Path to prompt configuration
        """
        self.model_config_path = Path(model_config_path)
        self.prompt_config_path = prompt_config_path
        
        # Load model configuration
        self.model_config = self._load_model_config()
        
        # Initialize LLM
        self.llm = self._initialize_llm()
        
        # Initialize prompt manager
        self.prompt_manager = PromptManager(prompt_config_path)
    
    def _load_model_config(self) -> Dict[str, Any]:
        """Load model configuration from YAML file.
        
        Returns:
            Configuration dictionary
        """
        try:
            with open(self.model_config_path, 'r') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            print(f"Error loading model config: {e}")
            return {
                "llm_model": "gpt-4o",
                "temperature": 0.2,
                "max_tokens": 1500
            }
    
    def _initialize_llm(self) -> ChatOpenAI:
        """Initialize the language model.
        
        Returns:
            Initialized ChatOpenAI instance
        """
        return ChatOpenAI(
            model=self.model_config.get("llm_model", "gpt-4o"),
            temperature=self.model_config.get("temperature", 0.2),
            max_tokens=self.model_config.get("max_tokens", 1500)
        )
    
    def generate_resume_queries(self, job_json: Dict[str, Any]) -> List[str]:
        """Generate search queries for resume retrieval based on job description.
        
        Args:
            job_json: Parsed job description
            
        Returns:
            List of search queries for resume retrieval
        """
        queries = []
        
        # Core job title query
        if job_json.get("title"):
            queries.append(f"{job_json['title']} experience")
        
        # Skills-based queries
        if job_json.get("required_skills"):
            skills = job_json["required_skills"][:5]  # Top 5 skills
            for skill in skills:
                queries.append(f"{skill} projects experience")
            
            # Combined skills query
            if len(skills) > 1:
                queries.append(" ".join(skills[:3]))
        
        # Tools and technology queries
        if job_json.get("tools"):
            for tool in job_json["tools"][:3]:  # Top 3 tools
                queries.append(f"{tool} development experience")
        
        # Experience level query
        if job_json.get("experience_required"):
            exp_query = f"{job_json['experience_required']} professional experience"
            queries.append(exp_query)
        
        # Responsibilities-based queries
        if job_json.get("responsibilities"):
            for resp in job_json["responsibilities"][:2]:  # Top 2 responsibilities
                # Extract key terms from responsibility
                key_terms = self._extract_key_terms(resp)
                if key_terms:
                    queries.append(" ".join(key_terms))
        
        return queries[:8]  # Limit to 8 queries to avoid overload
    
    def generate_cover_queries(self, job_json: Dict[str, Any]) -> List[str]:
        """Generate search queries for cover letter template retrieval.
        
        Args:
            job_json: Parsed job description
            
        Returns:
            List of search queries for cover letter templates
        """
        queries = []
        
        # Company and role-based queries
        if job_json.get("company"):
            queries.append(f"{job_json['company']} cover letter")
        
        if job_json.get("title"):
            queries.append(f"{job_json['title']} application letter")
        
        # Industry-based queries (inferred from skills/tools)
        industry_terms = self._infer_industry_terms(job_json)
        for term in industry_terms:
            queries.append(f"{term} cover letter template")
        
        # General templates
        queries.extend([
            "software developer cover letter",
            "professional application letter",
            "technology role cover letter"
        ])
        
        return queries[:6]  # Limit to 6 queries
    
    def _extract_key_terms(self, text: str) -> List[str]:
        """Extract key terms from text.
        
        Args:
            text: Input text
            
        Returns:
            List of key terms
        """
        import re
        
        # Common technical terms and action words
        important_terms = [
            "develop", "build", "create", "design", "implement", "maintain",
            "python", "java", "javascript", "react", "angular", "vue",
            "aws", "azure", "docker", "kubernetes", "api", "database",
            "machine learning", "ai", "data", "analytics", "cloud"
        ]
        
        text_lower = text.lower()
        found_terms = []
        
        for term in important_terms:
            if term in text_lower:
                found_terms.append(term)
        
        return found_terms[:3]  # Return top 3 terms
    
    def _infer_industry_terms(self, job_json: Dict[str, Any]) -> List[str]:
        """Infer industry terms from job description.
        
        Args:
            job_json: Job description data
            
        Returns:
            List of industry terms
        """
        terms = set()
        
        # Check skills for industry indicators
        skills = job_json.get("required_skills", [])
        tools = job_json.get("tools", [])
        all_tech = skills + tools
        
        tech_lower = [tech.lower() for tech in all_tech]
        
        # Software development indicators
        if any(tech in tech_lower for tech in ["python", "java", "javascript", "react", "angular"]):
            terms.add("software development")
            terms.add("web development")
        
        # Data science indicators
        if any(tech in tech_lower for tech in ["machine learning", "ai", "data science", "analytics"]):
            terms.add("data science")
            terms.add("analytics")
        
        # Cloud/DevOps indicators
        if any(tech in tech_lower for tech in ["aws", "azure", "docker", "kubernetes"]):
            terms.add("cloud computing")
            terms.add("devops")
        
        return list(terms)
    
    def tailor_resume(self, job_json: Dict[str, Any], retrieved_chunks: List) -> str:
        """Generate tailored resume based on job and retrieved chunks.
        
        Args:
            job_json: Parsed job description
            retrieved_chunks: Retrieved resume chunks
            
        Returns:
            Tailored resume content
        """
        try:
            # Format prompt
            prompt = self.prompt_manager.format_resume_optimization_prompt(
                job_json, retrieved_chunks
            )
            
            # Generate response
            messages = [
                SystemMessage(content="You are an expert resume optimizer. Follow the instructions exactly."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            return response.content.strip()
            
        except Exception as e:
            print(f"Error generating tailored resume: {e}")
            return "Error: Could not generate tailored resume"
    
    def generate_cover_letter(self, 
                            job_json: Dict[str, Any], 
                            resume: str, 
                            templates: List) -> str:
        """Generate cover letter based on job, resume, and templates.
        
        Args:
            job_json: Parsed job description
            resume: Tailored resume content
            templates: Retrieved cover letter templates
            
        Returns:
            Generated cover letter content
        """
        try:
            # Format prompt
            prompt = self.prompt_manager.format_cover_letter_prompt(
                job_json, resume, templates
            )
            
            # Generate response
            messages = [
                SystemMessage(content="You are an expert cover letter writer. Create professional, compelling content."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            return response.content.strip()
            
        except Exception as e:
            print(f"Error generating cover letter: {e}")
            return "Error: Could not generate cover letter"
    
    def validate_output(self, 
                       job_json: Dict[str, Any],
                       original_chunks: List,
                       resume: str, 
                       cover_letter: str) -> Dict[str, Any]:
        """Validate the generated resume and cover letter.
        
        Args:
            job_json: Original job description
            original_chunks: Original resume chunks for fact-checking
            resume: Generated resume
            cover_letter: Generated cover letter
            
        Returns:
            Validation results dictionary
        """
        try:
            # Format validation prompt
            prompt = self.prompt_manager.format_validation_prompt(
                job_json, original_chunks, resume, cover_letter
            )
            
            # Generate validation
            messages = [
                SystemMessage(content="You are a quality assurance expert. Return only valid JSON."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            
            # Parse JSON response
            try:
                validation_result = json.loads(response.content.strip())
                return validation_result
            except json.JSONDecodeError:
                # Fallback validation
                return {
                    "resume_valid": True,
                    "cover_letter_valid": True,
                    "issues": ["JSON parsing error in validation response"],
                    "recommendations": ["Manual review recommended"]
                }
                
        except Exception as e:
            print(f"Error validating output: {e}")
            return {
                "resume_valid": False,
                "cover_letter_valid": False,
                "issues": [f"Validation error: {str(e)}"],
                "recommendations": ["Retry generation or manual review"]
            }
    
    def parse_job_description(self, job_description_text: str) -> Dict[str, Any]:
        """Parse raw job description text into structured format.
        
        Args:
            job_description_text: Raw job description text
            
        Returns:
            Parsed job description dictionary
        """
        try:
            # Format parsing prompt
            prompt = self.prompt_manager.format_job_parsing_prompt(job_description_text)
            
            # Generate parsing
            messages = [
                SystemMessage(content="You are a job description parser. Return only valid JSON."),
                HumanMessage(content=prompt)
            ]
            
            response = self.llm.invoke(messages)
            
            # Parse JSON response
            try:
                parsed_job = json.loads(response.content.strip())
                return parsed_job
            except json.JSONDecodeError:
                print("Could not parse job description JSON, using fallback")
                return self._fallback_job_parsing(job_description_text)
                
        except Exception as e:
            print(f"Error parsing job description: {e}")
            return self._fallback_job_parsing(job_description_text)
    
    def _fallback_job_parsing(self, job_text: str) -> Dict[str, Any]:
        """Fallback job parsing using simple regex patterns.
        
        Args:
            job_text: Job description text
            
        Returns:
            Basic parsed job information
        """
        import re
        
        # Basic pattern matching
        title_pattern = r"(?:position|role|job title)[:\s]*([^\n,]+)"
        company_pattern = r"(?:company|organization)[:\s]*([^\n,]+)"
        
        title_match = re.search(title_pattern, job_text, re.IGNORECASE)
        company_match = re.search(company_pattern, job_text, re.IGNORECASE)
        
        # Extract common skills
        skill_keywords = [
            "python", "java", "javascript", "react", "angular", "vue",
            "aws", "azure", "docker", "kubernetes", "sql", "git"
        ]
        
        found_skills = []
        job_lower = job_text.lower()
        for skill in skill_keywords:
            if skill in job_lower:
                found_skills.append(skill.title())
        
        return {
            "title": title_match.group(1).strip() if title_match else "Software Engineer",
            "company": company_match.group(1).strip() if company_match else "Unknown Company",
            "required_skills": found_skills[:5],
            "experience_required": "2+ years",
            "tools": found_skills[:3],
            "keywords": found_skills,
            "responsibilities": ["Develop software solutions", "Collaborate with team"]
        }
    
    def generate_complete_application(self, 
                                    job_description_text: str,
                                    retriever: DocumentRetriever) -> Dict[str, Any]:
        """Generate complete job application (resume + cover letter).
        
        Args:
            job_description_text: Raw job description
            retriever: Document retriever instance
            
        Returns:
            Complete application package
        """
        # Parse job description
        job_json = self.parse_job_description(job_description_text)
        
        # Generate retrieval queries
        resume_queries = self.generate_resume_queries(job_json)
        cover_queries = self.generate_cover_queries(job_json)
        
        # Retrieve relevant documents
        resume_chunks = retriever.retrieve_diverse_chunks(resume_queries, "resume")
        cover_templates = retriever.retrieve_diverse_chunks(cover_queries, "cover_letter", max_chunks_per_query=2)
        
        # Generate tailored content
        tailored_resume = self.tailor_resume(job_json, resume_chunks)
        cover_letter = self.generate_cover_letter(job_json, tailored_resume, cover_templates)
        
        # Validate output
        validation = self.validate_output(job_json, resume_chunks, tailored_resume, cover_letter)
        
        return {
            "job_description": job_json,
            "resume_chunks_used": len(resume_chunks),
            "cover_templates_used": len(cover_templates),
            "tailored_resume": tailored_resume,
            "cover_letter": cover_letter,
            "validation": validation,
            "queries_used": {
                "resume_queries": resume_queries,
                "cover_queries": cover_queries
            }
        }