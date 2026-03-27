"""
Complete LinkedIn Job Application Automation Demo
==================================================

This demo shows how to use the complete RAG + Web Automation system
for end-to-end LinkedIn job applications.

Features demonstrated:
- Job-resume matching with RAG and FAISS
- Tailored content generation
- Web automation with Selenium/Playwright  
- Screening question handling with LLM
- Complete application submission

Setup Requirements:
1. Install automation dependencies:
   pip install -r requirements-automation.txt
   
2. For Playwright (if using):
   playwright install chromium
   
3. Set up your LinkedIn session (manual login required)
4. Configure your .env file with OpenAI API key
"""

import os
import sys
from pathlib import Path
from typing import List, Dict

# Add the parent directory to sys.path so we can import rag
sys.path.insert(0, str(Path(__file__).parent))

from rag.automation import LinkedInApplicationCoordinator
from rag.config.settings import Settings


def demo_single_job_application():
    """Demo: Process a single job application end-to-end."""
    
    print("🚀 LinkedIn Job Application Demo - Single Job")
    print("=" * 60)
    
    # Sample job data (replace with real LinkedIn job)
    job_url = "https://www.linkedin.com/jobs/view/1234567890/"
    job_description = """
Software Engineer - Python & AI

We are looking for a talented Software Engineer with experience in Python, 
machine learning, and AI development. The ideal candidate will have:

Requirements:
- 3+ years of Python development experience
- Experience with machine learning frameworks (scikit-learn, TensorFlow, PyTorch)
- Knowledge of REST APIs and web development
- Experience with databases (SQL, NoSQL)
- Strong problem-solving skills
- Bachelor's degree in Computer Science or related field

Preferred:
- Experience with cloud platforms (AWS, Azure, GCP)
- Knowledge of LangChain and LLM integration
- Experience with vector databases
- DevOps experience (Docker, Kubernetes)

Join our innovative team working on cutting-edge AI applications!
"""
    
    # Initialize coordinator
    print("🔧 Initializing LinkedIn Application Coordinator...")
    
    coordinator = LinkedInApplicationCoordinator(
        automation_type="selenium",  # or "playwright"
        headless=False,  # Set to True for headless mode
        user_data_dir=None  # Set to Chrome user data dir for session persistence
    )
    
    print("✅ Coordinator initialized")
    
    # Process the application
    print("\n🎯 Processing job application...")
    
    result = coordinator.process_complete_application(
        job_url=job_url,
        job_description=job_description,
        apply_threshold=0.7,  # Apply if match score >= 0.7
        dry_run=True  # Set to False to actually submit applications
    )
    
    # Display results
    print("\n📊 APPLICATION RESULTS:")
    print("=" * 40)
    print(f"Success: {result['success']}")
    print(f"Timestamp: {result['timestamp']}")
    
    if result.get('error'):
        print(f"❌ Error: {result['error']}")
    
    # Show step details
    print("\n📋 STEP DETAILS:")
    for step, details in result.get('steps', {}).items():
        status = "✅" if details.get('success') else "❌"
        print(f"{status} {step}: {details}")
    
    return result


def demo_batch_job_processing():
    """Demo: Process multiple jobs in batch."""
    
    print("\n🔄 LinkedIn Job Application Demo - Batch Processing")
    print("=" * 60)
    
    # Sample job batch (replace with real job URLs and descriptions)
    job_batch = [
        {
            "url": "https://www.linkedin.com/jobs/view/1111111111/",
            "description": """
Python Developer - Backend Systems
Looking for a backend Python developer with Django/Flask experience.
Requirements: 2+ years Python, REST APIs, databases, testing.
"""
        },
        {
            "url": "https://www.linkedin.com/jobs/view/2222222222/", 
            "description": """
AI Engineer - Machine Learning
Seeking ML engineer for computer vision projects.
Requirements: Python, TensorFlow/PyTorch, computer vision, 3+ years experience.
"""
        },
        {
            "url": "https://www.linkedin.com/jobs/view/3333333333/",
            "description": """
Full Stack Developer - React & Python
Full stack role with React frontend and Python backend.
Requirements: React, Python, FastAPI, PostgreSQL, cloud deployment.
"""
        }
    ]
    
    # Initialize coordinator
    coordinator = LinkedInApplicationCoordinator(
        automation_type="selenium",
        headless=False,
        user_data_dir=None
    )
    
    # Process batch
    results = coordinator.batch_process_jobs(
        job_data=job_batch,
        apply_threshold=0.6,
        dry_run=True,  # Set to False for actual submissions
        delay_between_jobs=30  # 30 seconds between applications
    )
    
    return results


def demo_rag_analysis_only():
    """Demo: Just show RAG analysis without web automation."""
    
    print("\n🔍 LinkedIn Job Application Demo - RAG Analysis Only")
    print("=" * 60)
    
    from rag.main import LinkedInJobApplicationAgent
    
    # Initialize just the RAG agent
    agent = LinkedInJobApplicationAgent()
    
    job_description = """
Senior Python Developer
We need an experienced Python developer for our fintech team.

Requirements:
- 5+ years Python development
- Experience with Django or Flask frameworks
- Knowledge of financial systems and trading
- Database design and optimization
- API development and integration
- Testing and code quality practices

Preferred:
- Experience with microservices architecture
- Cloud platform knowledge (AWS preferred)
- Machine learning experience
- Financial data analysis background
"""
    
    print("🔍 Analyzing job-resume match...")
    
    # Analyze the match
    match_result = agent.analyze_job_resume_match(job_description)
    
    # Display detailed analysis
    agent.print_match_analysis(match_result)
    
    # Generate application materials
    if match_result.apply_decision.lower() == "apply":
        print("\n📝 Generating application materials...")
        
        application_result = agent.process_job_application(job_description)
        
        print("\n📄 GENERATED TAILORED RESUME:")
        print("-" * 40)
        print(application_result.get("tailored_resume", "")[:500] + "...")
        
        print("\n💌 GENERATED COVER LETTER:")
        print("-" * 40)
        print(application_result.get("cover_letter", "")[:500] + "...")
    
    return match_result


def setup_instructions():
    """Print setup instructions for the demo."""
    
    print("🛠️  SETUP INSTRUCTIONS")
    print("=" * 60)
    
    print("\n1. Install Automation Dependencies:")
    print("   pip install -r requirements-automation.txt")
    
    print("\n2. For Playwright (optional):")
    print("   playwright install chromium")
    
    print("\n3. LinkedIn Session Setup:")
    print("   - The automation requires you to be logged into LinkedIn")
    print("   - You can either:")
    print("     a) Log in manually when the browser opens")
    print("     b) Use a persistent user data directory")
    
    print("\n4. Environment Variables:")
    print("   - Ensure OPENAI_API_KEY is set in your .env file")
    print("   - Optionally set LINKEDIN_USER_DATA_DIR")
    
    print("\n5. Resume and Cover Letter Data:")
    print("   - Place your resume and cover letter files in rag/data/")
    print("   - Run the ingestion script if you haven't already:")
    print("     python rag/ingestion/build_index.py")
    
    print("\n⚠️  IMPORTANT NOTES:")
    print("   - Start with dry_run=True to test without submitting")
    print("   - Be respectful with automation frequency")
    print("   - LinkedIn's terms of service apply")
    print("   - Use automation responsibly and ethically")


def main():
    """Run the complete demo."""
    
    print("🎯 LinkedIn Job Application Automation - Complete Demo")
    print("=" * 80)
    
    # Check if user wants setup instructions
    response = input("\nDo you need setup instructions? (y/n): ").lower().strip()
    if response == 'y':
        setup_instructions()
        return
    
    # Demo menu
    print("\nSelect demo to run:")
    print("1. RAG Analysis Only (no web automation)")
    print("2. Single Job Application (with web automation)")
    print("3. Batch Job Processing")
    print("4. Setup Instructions")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    try:
        if choice == "1":
            demo_rag_analysis_only()
        elif choice == "2":
            demo_single_job_application()
        elif choice == "3":
            demo_batch_job_processing()
        elif choice == "4":
            setup_instructions()
        else:
            print("❌ Invalid choice")
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed: {e}")
        print("\nTip: Make sure you've followed the setup instructions")
        print("Tip: Start with demo option 1 (RAG Analysis Only) to test basic functionality")


if __name__ == "__main__":
    main()