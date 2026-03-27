"""
Main entry point for the LinkedIn Auto Job Application Agent.
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

# Add the parent directory to Python path so we can import rag modules
current_dir = Path(__file__).parent
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from dotenv import load_dotenv

from rag.generation.generator import ContentGenerator
from rag.retrieval.retriever import DocumentRetriever
from rag.retrieval.reranker import DocumentReranker
from rag.agent.graph import JobApplicationGraph
from rag.agent.state import WorkflowConfig, DEFAULT_WORKFLOW_CONFIG
from rag.ingestion.build_index import FAISSIndexBuilder


class LinkedInJobApplicationAgent:
    """Main class for the LinkedIn Auto Job Application Agent."""
    
    def __init__(self, 
                 data_dir: str = "rag/data",
                 index_dir: str = "rag/vectorstore/faiss_index",
                 config_dir: str = "rag/config"):
        """Initialize the job application agent.
        
        Args:
            data_dir: Directory containing resumes and cover letters
            index_dir: Directory for FAISS indexes
            config_dir: Directory containing configuration files
        """
        self.data_dir = Path(data_dir)
        self.index_dir = Path(index_dir)
        self.config_dir = Path(config_dir)
        
        # Load environment variables
        load_dotenv()
        
        # Verify API key
        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("OPENAI_API_KEY not found in environment variables")
        
        # Initialize components
        self.generator = None
        self.retriever = None
        self.reranker = None
        self.graph = None
        
        print("🤖 LinkedIn Job Application Agent initialized")
    
    def setup(self, rebuild_indexes: bool = False) -> None:
        """Setup all components of the agent.
        
        Args:
            rebuild_indexes: Whether to rebuild FAISS indexes from scratch
        """
        print("⚙️ Setting up agent components...")
        
        # Setup FAISS indexes
        self._setup_indexes(rebuild_indexes)
        
        # Initialize components
        self._initialize_components()
        
        # Create workflow graph
        self._create_workflow()
        
        print("✅ Agent setup complete!")
    
    def _setup_indexes(self, rebuild: bool = False) -> None:
        """Setup FAISS indexes.
        
        Args:
            rebuild: Whether to rebuild indexes
        """
        print("📚 Setting up FAISS indexes...")
        
        index_builder = FAISSIndexBuilder(str(self.index_dir))
        
        # Check if indexes exist
        stats = index_builder.get_index_stats()
        resume_exists = stats["resume"]["exists"]
        cover_exists = stats["cover_letter"]["exists"]
        
        if rebuild or not resume_exists or not cover_exists:
            print("🔨 Building FAISS indexes...")
            indexes = index_builder.build_indexes_from_data(str(self.data_dir))
            
            if indexes["resume"]:
                print(f"✓ Resume index: {indexes['resume'].index.ntotal} vectors")
            else:
                print("⚠️ Resume index creation failed")
                
            if indexes["cover_letter"]:
                print(f"✓ Cover letter index: {indexes['cover_letter'].index.ntotal} vectors")
            else:
                print("⚠️ Cover letter index creation failed")
        else:
            print("✓ Using existing FAISS indexes")
            print(f"  - Resume vectors: {stats['resume'].get('total_vectors', 0)}")
            print(f"  - Cover letter vectors: {stats['cover_letter'].get('total_vectors', 0)}")
    
    def _initialize_components(self) -> None:
        """Initialize all agent components."""
        print("🧩 Initializing components...")
        
        # Initialize content generator
        self.generator = ContentGenerator(
            str(self.config_dir / "model_config.yaml"),
            str(self.config_dir / "prompt_config.yaml")
        )
        
        # Initialize document retriever
        self.retriever = DocumentRetriever(
            config_path=str(self.config_dir / "retriever_config.yaml"),
            index_dir=str(self.index_dir)
        )
        
        # Initialize reranker
        self.reranker = DocumentReranker()
        
        print("✓ Components initialized")
    
    def _create_workflow(self) -> None:
        """Create the LangGraph workflow."""
        print("📊 Creating workflow graph...")
        
        self.graph = JobApplicationGraph(
            generator=self.generator,
            retriever=self.retriever,
            reranker=self.reranker,
            config=DEFAULT_WORKFLOW_CONFIG
        )
        
        # Compile the graph
        self.graph.compile_graph()
        
        print("✓ Workflow graph created and compiled")
    
    def analyze_job_resume_match(self, 
                                job_description: str,
                                match_threshold: float = 0.75) -> Dict[str, Any]:
        """Analyze job-resume match with similarity scoring and decision making.
        
        Args:
            job_description: Raw job description text
            match_threshold: Similarity score threshold for Apply decision (0.0-1.0)
            
        Returns:
            Job-resume matching analysis with scores and recommendations
        """
        if not self.generator or not self.retriever:
            raise RuntimeError("Agent not setup. Call setup() first.")
        
        print("🔍 Analyzing job-resume match...")
        start_time = time.time()
        
        try:
            # Step 1 & 2: Parse job description into structured JSON
            job_json = self.generator.parse_job_description(job_description)
            print(f"✓ Job parsed: {job_json.get('title', 'Unknown')} at {job_json.get('company', 'Unknown')}")
            
            # Step 3: Generate semantic search queries from job requirements
            resume_queries = self.generator.generate_resume_queries(job_json)
            print(f"✓ Generated {len(resume_queries)} search queries")
            
            # Step 4: Retrieve matching resume data with similarity scores
            matching_chunks = []
            similarity_scores = []
            
            for query in resume_queries[:5]:  # Top 5 queries for efficiency
                chunks_with_scores = self.retriever.retrieve_with_scores(query, "resume", k=3)
                for chunk, score in chunks_with_scores:
                    matching_chunks.append(chunk)
                    similarity_scores.append(score)
            
            if not matching_chunks:
                return self._create_no_match_result(job_json, "No matching resume data found")
            
            # Step 5: Calculate overall match score and analyze skills
            avg_similarity = sum(similarity_scores) / len(similarity_scores) if similarity_scores else 0.0
            max_similarity = max(similarity_scores) if similarity_scores else 0.0
            overall_match_score = (avg_similarity * 0.4 + max_similarity * 0.6)  # Weighted score
            
            # Extract skills from resume chunks
            resume_skills = self._extract_skills_from_chunks(matching_chunks)
            job_required_skills = set([skill.lower().strip() for skill in job_json.get('required_skills', [])])
            job_tools = set([tool.lower().strip() for tool in job_json.get('tools', [])])
            all_job_requirements = job_required_skills.union(job_tools)
            
            # Find matching and missing skills
            resume_skills_lower = set([skill.lower().strip() for skill in resume_skills])
            matching_skills = list(resume_skills_lower.intersection(all_job_requirements))
            missing_skills = list(all_job_requirements - resume_skills_lower)
            
            # Step 5: Make Apply/Don't Apply decision
            skill_match_ratio = len(matching_skills) / len(all_job_requirements) if all_job_requirements else 0.0
            
            # Combined decision criteria
            final_score = (overall_match_score * 0.6 + skill_match_ratio * 0.4)
            should_apply = final_score >= match_threshold
            decision = "Apply" if should_apply else "Do Not Apply"
            
            processing_time = time.time() - start_time
            
            # Step 6: Return structured output
            result = {
                "match_score": round(final_score, 3),
                "similarity_score": round(overall_match_score, 3),
                "skill_match_ratio": round(skill_match_ratio, 3),
                "matching_skills": matching_skills,
                "missing_skills": missing_skills,
                "decision": decision,
                "should_apply": should_apply,
                "job_info": {
                    "title": job_json.get('title', 'Unknown'),
                    "company": job_json.get('company', 'Unknown'),
                    "required_skills": job_json.get('required_skills', []),
                    "tools": job_json.get('tools', []),
                    "experience_required": job_json.get('experience_required', 'Unknown')
                },
                "analysis_details": {
                    "resume_chunks_analyzed": len(matching_chunks),
                    "search_queries_used": len(resume_queries),
                    "avg_similarity_score": round(avg_similarity, 3),
                    "max_similarity_score": round(max_similarity, 3),
                    "total_resume_skills_found": len(resume_skills),
                    "match_threshold": match_threshold,
                    "processing_time": round(processing_time, 2)
                },
                "recommendation": self._get_recommendation(final_score, skill_match_ratio, matching_skills, missing_skills)
            }
            
            print(f"✓ Match analysis completed in {processing_time:.2f}s")
            print(f"📊 Final Score: {final_score:.3f}, Decision: {decision}")
            return result
            
        except Exception as e:
            return self._create_error_result(str(e), job_description)
    
    def process_job_application(self, 
                              job_description: str,
                              config: Optional[WorkflowConfig] = None) -> Dict[str, Any]:
        """Process a job application end-to-end (original method for resume/cover letter generation).
        
        Args:
            job_description: Raw job description text
            config: Optional workflow configuration override
            
        Returns:
            Complete application results
        """
        if not self.graph:
            raise RuntimeError("Agent not setup. Call setup() first.")
        
        print("🎯 Processing job application...")
        start_time = time.time()
        
        # Process the application
        result = self.graph.process_job_application(
            job_description_text=job_description,
            config=config
        )
        
        processing_time = time.time() - start_time
        result["processing_time"] = processing_time
        
        print(f"⏱️ Processing completed in {processing_time:.2f}s")
        return result
    
    def print_application_summary(self, result: Dict[str, Any]) -> None:
        """Print a formatted summary of the application results.
        
        Args:
            result: Application processing results
        """
        print("\n" + "="*60)
        print("📋 JOB APPLICATION SUMMARY")
        print("="*60)
        
        # Status
        status = result.get("status", "unknown")
        success_icon = "✅" if result.get("success", False) else "❌"
        print(f"{success_icon} Status: {status}")
        
        # Job info
        job_info = result.get("job_info", {})
        if job_info:
            print(f"🏢 Company: {job_info.get('company', 'Unknown')}")
            print(f"💼 Position: {job_info.get('title', 'Unknown')}")
            print(f"⭐ Required Skills: {', '.join(job_info.get('required_skills', [])[:5])}")
        
        # Content stats
        resume = result.get("tailored_resume", "")
        cover_letter = result.get("cover_letter", "")
        print(f"📝 Resume Length: {len(resume)} characters")
        print(f"💌 Cover Letter Length: {len(cover_letter)} characters")
        
        # Validation
        validation = result.get("validation", {})
        if validation:
            resume_valid = validation.get("resume_valid", False)
            cover_valid = validation.get("cover_letter_valid", False)
            print(f"✓ Resume Valid: {'Yes' if resume_valid else 'No'}")
            print(f"✓ Cover Letter Valid: {'Yes' if cover_valid else 'No'}")
            
            issues = validation.get("issues", [])
            if issues:
                print(f"⚠️ Issues: {', '.join(issues[:3])}")
        
        # Processing stats
        metadata = result.get("metadata", {})
        if "processing_time" in result:
            print(f"⏱️ Processing Time: {result['processing_time']:.2f}s")
        
        # Errors
        errors = result.get("errors", [])
        if errors:
            print(f"❌ Errors: {len(errors)}")
            for error in errors[:3]:
                print(f"   - {error}")
        
        print("="*60)
    
    def print_generated_content(self, result: Dict[str, Any]) -> None:
        """Print the generated resume and cover letter.
        
        Args:
            result: Application processing results
        """
        print("\n" + "="*60)
        print("📄 GENERATED CONTENT")
        print("="*60)
        
        # Tailored Resume
        resume = result.get("tailored_resume", "")
        if resume:
            print("\n📝 TAILORED RESUME:")
            print("-" * 40)
            print(resume)
        else:
            print("\n❌ No resume generated")
        
        # Cover Letter
        cover_letter = result.get("cover_letter", "")
        if cover_letter:
            print("\n💌 COVER LETTER:")
            print("-" * 40)
            print(cover_letter)
        else:
            print("\n❌ No cover letter generated")
        
        print("\n" + "="*60)
    
    def print_match_analysis(self, result: Dict[str, Any]) -> None:
        """Print formatted job-resume match analysis.
        
        Args:
            result: Match analysis results
        """
        print("\n" + "="*60)
        print("🎯 JOB-RESUME MATCH ANALYSIS")
        print("="*60)
        
        # Decision and scores
        decision = result.get("decision", "Unknown")
        decision_icon = "✅" if result.get("should_apply", False) else "❌"
        print(f"{decision_icon} Decision: {decision}")
        print(f"📊 Match Score: {result.get('match_score', 0):.3f}")
        print(f"🔍 Similarity Score: {result.get('similarity_score', 0):.3f}")
        print(f"⚡ Skill Match Ratio: {result.get('skill_match_ratio', 0):.3f}")
        
        # Job details
        job_info = result.get("job_info", {})
        print(f"\n🏢 Company: {job_info.get('company', 'Unknown')}")
        print(f"💼 Position: {job_info.get('title', 'Unknown')}")
        print(f"🎓 Experience Required: {job_info.get('experience_required', 'Unknown')}")
        
        # Skills analysis
        matching_skills = result.get("matching_skills", [])
        missing_skills = result.get("missing_skills", [])
        
        print(f"\n✅ Matching Skills ({len(matching_skills)}):")
        if matching_skills:
            for skill in matching_skills[:10]:  # Show top 10
                print(f"   • {skill.title()}")
        else:
            print("   • No matching skills found")
        
        print(f"\n❌ Missing Skills ({len(missing_skills)}):")
        if missing_skills:
            for skill in missing_skills[:10]:  # Show top 10
                print(f"   • {skill.title()}")
        else:
            print("   • No missing skills")
        
        # Recommendation
        recommendation = result.get("recommendation", "No recommendation available")
        print(f"\n💡 Recommendation:\n{recommendation}")
        
        # Analysis details
        details = result.get("analysis_details", {})
        print(f"\n📈 Analysis Details:")
        print(f"   • Resume chunks analyzed: {details.get('resume_chunks_analyzed', 0)}")
        print(f"   • Search queries used: {details.get('search_queries_used', 0)}")
        print(f"   • Processing time: {details.get('processing_time', 0)}s")
        
        print("="*60)
    
    def _extract_skills_from_chunks(self, chunks) -> list:
        """Extract skills from resume chunks.
        
        Args:
            chunks: List of document chunks
            
        Returns:
            List of identified skills
        """
        skills = set()
        
        for chunk in chunks:
            # Extract skills from metadata if available
            if hasattr(chunk, 'metadata') and chunk.metadata.get('skills'):
                skills.update(chunk.metadata['skills'])
            
            # Extract skills from content using pattern matching
            content = chunk.page_content if hasattr(chunk, 'page_content') else str(chunk)
            content_lower = content.lower()
            
            # Common skill patterns
            skill_patterns = [
                'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'sql', 'html', 'css',
                'react', 'angular', 'vue', 'node.js', 'express', 'django', 'flask', 'fastapi',
                'aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins', 'git', 'linux', 'windows',
                'postgresql', 'mongodb', 'mysql', 'redis', 'elasticsearch',
                'machine learning', 'ai', 'data science', 'analytics', 'tensorflow', 'pytorch',
                'agile', 'scrum', 'devops', 'ci/cd', 'rest', 'api', 'microservices'
            ]
            
            for skill in skill_patterns:
                if skill in content_lower:
                    skills.add(skill)
        
        return list(skills)
    
    def _get_recommendation(self, final_score: float, skill_ratio: float, matching_skills: list, missing_skills: list) -> str:
        """Generate recommendation based on analysis.
        
        Args:
            final_score: Overall match score
            skill_ratio: Skill match ratio
            matching_skills: List of matching skills
            missing_skills: List of missing skills
            
        Returns:
            Recommendation text
        """
        if final_score >= 0.8:
            return f"🌟 Excellent match! You have {len(matching_skills)} relevant skills. This role aligns very well with your background. Strongly recommend applying."
        elif final_score >= 0.6:
            return f"👍 Good match! You meet {len(matching_skills)} key requirements. Consider applying and highlight your relevant experience. You may want to address the missing skills: {', '.join(missing_skills[:3])}."
        elif final_score >= 0.4:
            return f"⚖️ Moderate match. You have {len(matching_skills)} relevant skills but are missing {len(missing_skills)} key requirements. Consider if you can quickly learn: {', '.join(missing_skills[:3])}."
        else:
            return f"⚠️ Low match. You're missing many key requirements ({len(missing_skills)} skills). Consider focusing on roles that better match your current skillset or invest in learning: {', '.join(missing_skills[:5])}."
    
    def _create_no_match_result(self, job_json: Dict, reason: str) -> Dict[str, Any]:
        """Create result for no match scenarios."""
        return {
            "match_score": 0.0,
            "similarity_score": 0.0,
            "skill_match_ratio": 0.0,
            "matching_skills": [],
            "missing_skills": job_json.get('required_skills', []) + job_json.get('tools', []),
            "decision": "Do Not Apply",
            "should_apply": False,
            "job_info": job_json,
            "error": reason,
            "recommendation": f"❌ Unable to analyze match: {reason}"
        }
    
    def _create_error_result(self, error_msg: str, job_description: str) -> Dict[str, Any]:
        """Create result for error scenarios."""
        return {
            "match_score": 0.0,
            "similarity_score": 0.0,
            "skill_match_ratio": 0.0,
            "matching_skills": [],
            "missing_skills": [],
            "decision": "Error",
            "should_apply": False,
            "job_info": {},
            "error": error_msg,
            "recommendation": f"❌ Analysis failed: {error_msg}"
        }
    
    def get_agent_stats(self) -> Dict[str, Any]:
        """Get comprehensive agent statistics.
        
        Returns:
            Agent statistics dictionary
        """
        stats = {
            "setup_complete": self.graph is not None,
            "data_directory": str(self.data_dir),
            "index_directory": str(self.index_dir),
            "config_directory": str(self.config_dir)
        }
        
        if self.graph:
            stats["workflow"] = self.graph.get_workflow_stats()
        
        return stats


def main():
    """Main function demonstrating the agent."""
    
    # Sample job description
    SAMPLE_JOB_DESCRIPTION = """
Software Engineer - Full Stack Development
Company: TechCorp Solutions

We are seeking a talented Full Stack Software Engineer to join our dynamic development team. 

Required Skills:
- Python, JavaScript, React, Node.js
- Experience with AWS cloud services
- Database design (PostgreSQL, MongoDB)
- RESTful API development
- Git version control

Responsibilities:
- Develop and maintain web applications
- Design and implement RESTful APIs
- Collaborate with cross-functional teams
- Write clean, maintainable code
- Participate in code reviews

Experience Required: 3+ years of software development experience

Tools: Docker, Jenkins, AWS, PostgreSQL, MongoDB, React, Node.js

We offer competitive salary, excellent benefits, and opportunities for professional growth.
    """.strip()
    
    try:
        # Initialize agent
        agent = LinkedInJobApplicationAgent()
        
        # Setup agent (will build indexes if they don't exist)
        agent.setup(rebuild_indexes=False)  # Set to True to force rebuild
        
        # Demonstrate job-resume matching analysis
        print("\n🎯 Analyzing job-resume match...")
        match_result = agent.analyze_job_resume_match(SAMPLE_JOB_DESCRIPTION, match_threshold=0.7)
        
        # Print match analysis
        agent.print_match_analysis(match_result)
        
        # Also demonstrate full application generation if match score is good
        if match_result.get("should_apply", False):
            print("\n🚀 Match score suggests applying! Generating tailored application...")
            app_result = agent.process_job_application(SAMPLE_JOB_DESCRIPTION)
            agent.print_application_summary(app_result)
        else:
            print("\n⏭️ Match score suggests not applying. Skipping application generation.")
        
        # Print agent stats
        print("\n📊 AGENT STATISTICS:")
        stats = agent.get_agent_stats()
        for key, value in stats.items():
            if key != "workflow":
                print(f"  {key}: {value}")
        
        print("\n🎉 Agent demonstration completed!")
        
    except Exception as e:
        print(f"❌ Error running agent: {e}")
        raise


if __name__ == "__main__":
    main()