"""
Complete LinkedIn job application automation coordinator.
Integrates RAG system with web automation for end-to-end application.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import tempfile

from .web_automator import LinkedInAutomator
from .screening_handler import ScreeningQuestionHandler
from ..main import LinkedInJobApplicationAgent
from ..config.settings import Settings


class LinkedInApplicationCoordinator:
    """Coordinates complete LinkedIn job application process."""
    
    def __init__(self,
                 automation_type: str = "selenium",
                 headless: bool = False,
                 user_data_dir: Optional[str] = None,
                 settings: Optional[Settings] = None):
        """Initialize the application coordinator.
        
        Args:
            automation_type: "selenium" or "playwright"
            headless: Whether to run browser headlessly
            user_data_dir: Browser user data directory for session persistence
            settings: Application settings
        """
        self.settings = settings or Settings()
        
        # Initialize components
        self.rag_agent = LinkedInJobApplicationAgent(settings=self.settings)
        self.web_automator = LinkedInAutomator(
            automation_type=automation_type,
            headless=headless,
            user_data_dir=user_data_dir
        )
        self.screening_handler = ScreeningQuestionHandler()
        
        print("🚀 LinkedIn Application Coordinator initialized")
    
    def process_complete_application(self, 
                                   job_url: str,
                                   job_description: str,
                                   apply_threshold: float = 0.8,
                                   dry_run: bool = True) -> Dict[str, Any]:
        """Process complete job application from analysis to submission.
        
        Args:
            job_url: LinkedIn job URL
            job_description: Job description text
            apply_threshold: Minimum match score to proceed with application
            dry_run: If True, don't actually submit (for testing)
            
        Returns:
            Complete application result with all steps
        """
        result = {
            "job_url": job_url,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "steps": {},
            "success": False,
            "error": None
        }
        
        try:
            print("🔍 Step 1: Analyzing job-resume match...")
            
            # Step 1: RAG Analysis
            match_analysis = self.rag_agent.analyze_job_resume_match(job_description)
            result["steps"]["rag_analysis"] = match_analysis
            
            print(f"📊 Match Score: {match_analysis.match_score:.3f}")
            print(f"🎯 Decision: {match_analysis.apply_decision}")
            
            # Check if we should proceed
            if match_analysis.match_score < apply_threshold:
                result["error"] = f"Match score {match_analysis.match_score:.3f} below threshold {apply_threshold}"
                print(f"❌ {result['error']}")
                return result
            
            if match_analysis.apply_decision.lower() != "apply":
                result["error"] = f"RAG decision: {match_analysis.apply_decision}"
                print(f"❌ {result['error']}")
                return result
            
            print("✅ Job analysis passed - proceeding with application")
            
            # Step 2: Generate application materials
            print("📝 Step 2: Generating application materials...")
            
            application_result = self.rag_agent.process_job_application(job_description)
            result["steps"]["content_generation"] = {
                "tailored_resume": application_result.get("tailored_resume", ""),
                "cover_letter": application_result.get("cover_letter", ""),
                "success": bool(application_result.get("tailored_resume"))
            }
            
            if not application_result.get("tailored_resume"):
                result["error"] = "Failed to generate application materials"
                print(f"❌ {result['error']}")
                return result
            
            print("✅ Application materials generated")
            
            # Step 3: Start browser and navigate
            print("🌐 Step 3: Starting browser automation...")
            
            if not self.web_automator.start_browser():
                result["error"] = "Failed to start browser"
                print(f"❌ {result['error']}")
                return result
            
            result["steps"]["browser_start"] = {"success": True}
            
            # Navigate to job
            if not self.web_automator.navigate_to_job(job_url):
                result["error"] = "Failed to navigate to job URL"
                print(f"❌ {result['error']}")
                return result
            
            result["steps"]["navigation"] = {"success": True}
            print("✅ Navigated to job posting")
            
            # Step 4: Check login status
            print("🔐 Step 4: Checking login status...")
            
            if not self.web_automator.is_logged_in():
                result["error"] = "User not logged in to LinkedIn"
                print("❌ Please log in to LinkedIn first")
                return result
            
            result["steps"]["login_check"] = {"success": True}
            print("✅ User is logged in")
            
            # Step 5: Check for Easy Apply
            print("🔍 Step 5: Looking for Easy Apply button...")
            
            if not self.web_automator.find_apply_button():
                result["error"] = "Easy Apply button not found"
                print("❌ This job doesn't support Easy Apply")
                return result
            
            result["steps"]["apply_button_check"] = {"success": True}
            print("✅ Easy Apply available")
            
            # Step 6: Start application process
            if not dry_run:
                print("🚀 Step 6: Starting application process...")
                
                if not self.web_automator.start_application():
                    result["error"] = "Failed to start application"
                    print(f"❌ {result['error']}")
                    return result
                
                result["steps"]["application_start"] = {"success": True}
                print("✅ Application modal opened")
                
                # Step 7: Fill application form
                print("📋 Step 7: Filling application form...")
                
                form_result = self._fill_application_form(
                    application_result.get("tailored_resume", ""),
                    application_result.get("cover_letter", ""),
                    match_analysis,
                    job_description
                )
                
                result["steps"]["form_filling"] = form_result
                
                if not form_result["success"]:
                    result["error"] = "Failed to fill application form"
                    print(f"❌ {result['error']}")
                    return result
                
                print("✅ Application form completed")
                
                # Step 8: Submit application (final step)
                print("📤 Step 8: Submitting application...")
                
                if self.web_automator.submit_application():
                    result["steps"]["submission"] = {"success": True}
                    result["success"] = True
                    print("🎉 Application submitted successfully!")
                else:
                    result["steps"]["submission"] = {"success": False}
                    result["error"] = "Failed to submit application"
                    print(f"❌ {result['error']}")
                    
            else:
                print("🧪 DRY RUN: Skipping actual application submission")
                result["steps"]["dry_run"] = {"success": True}
                result["success"] = True
                print("✅ Dry run completed successfully")
            
            return result
            
        except Exception as e:
            result["error"] = str(e)
            print(f"❌ Application process failed: {e}")
            return result
            
        finally:
            # Always close browser
            self.web_automator.close_browser()
    
    def _fill_application_form(self,
                              tailored_resume: str,
                              cover_letter: str,
                              match_analysis: Any,
                              job_description: str) -> Dict[str, Any]:
        """Fill the LinkedIn application form with generated content.
        
        Args:
            tailored_resume: Generated resume content
            cover_letter: Generated cover letter
            match_analysis: RAG match analysis result
            job_description: Original job description
            
        Returns:
            Form filling result
        """
        form_result = {
            "resume_upload": False,
            "cover_letter_fill": False,
            "screening_questions": [],
            "success": False
        }
        
        try:
            # Step 1: Upload resume (if we have PDF)
            print("📄 Uploading tailored resume...")
            
            # Create temporary resume PDF (simplified - in production you'd generate actual PDF)
            resume_pdf_path = self._create_temp_resume_pdf(tailored_resume)
            
            if resume_pdf_path and self.web_automator.upload_resume(resume_pdf_path):
                form_result["resume_upload"] = True
                print("✅ Resume uploaded")
            else:
                print("⚠️ Resume upload failed or not required")
            
            # Step 2: Fill cover letter
            print("💌 Filling cover letter...")
            
            if self.web_automator.fill_cover_letter(cover_letter):
                form_result["cover_letter_fill"] = True
                print("✅ Cover letter filled")
            else:
                print("⚠️ Cover letter field not found or not required")
            
            # Step 3: Handle screening questions
            print("❓ Processing screening questions...")
            
            questions = self.web_automator.get_screening_questions()
            
            if questions:
                print(f"Found {len(questions)} screening questions")
                
                # Get resume content for screening answers
                resume_content = getattr(match_analysis, 'retrieved_chunks', '')[:1500]  # Limit for context
                
                for question_data in questions:
                    question_text = question_data["question"]
                    selector = question_data["selector"]
                    input_type = question_data["type"]
                    
                    print(f"  📝 Answering: {question_text[:60]}...")
                    
                    # Generate answer using screening handler
                    answer = self.screening_handler.generate_smart_answer(
                        question=question_text,
                        resume_content=resume_content,
                        job_details=job_description[:500]  # Brief context
                    )
                    
                    # Fill the answer
                    if self.web_automator.answer_screening_question(selector, answer, input_type):
                        form_result["screening_questions"].append({
                            "question": question_text,
                            "answer": answer,
                            "success": True
                        })
                        print(f"  ✅ Answered with: {answer[:40]}...")
                    else:
                        form_result["screening_questions"].append({
                            "question": question_text,
                            "answer": answer,
                            "success": False
                        })
                        print(f"  ❌ Failed to fill answer")
            else:
                print("⚠️ No screening questions found")
            
            # Determine overall success
            # Success if we uploaded resume OR filled cover letter OR answered questions
            form_result["success"] = (
                form_result["resume_upload"] or 
                form_result["cover_letter_fill"] or 
                len(form_result["screening_questions"]) > 0
            )
            
            return form_result
            
        except Exception as e:
            print(f"❌ Form filling failed: {e}")
            form_result["error"] = str(e)
            return form_result
    
    def _create_temp_resume_pdf(self, resume_content: str) -> Optional[str]:
        """Create a temporary PDF file from resume content.
        
        Note: This is a simplified version. In production, you'd use a proper
        PDF generation library like reportlab or weasyprint.
        
        Args:
            resume_content: Resume text content
            
        Returns:
            Path to temporary PDF file or None if failed
        """
        try:
            # For now, create a simple text file
            # In production, generate actual PDF
            temp_dir = Path(tempfile.gettempdir())
            temp_file = temp_dir / f"linkedin_resume_{int(time.time())}.txt"
            
            with open(temp_file, 'w', encoding='utf-8') as f:
                f.write("TAILORED RESUME\n\n")
                f.write(resume_content)
            
            print(f"📄 Temporary resume created: {temp_file}")
            return str(temp_file)
            
        except Exception as e:
            print(f"❌ Failed to create resume file: {e}")
            return None
    
    def batch_process_jobs(self,
                          job_data: List[Dict[str, str]],
                          apply_threshold: float = 0.8,
                          dry_run: bool = True,
                          delay_between_jobs: int = 30) -> List[Dict[str, Any]]:
        """Process multiple job applications in batch.
        
        Args:
            job_data: List of {'url': str, 'description': str} job data
            apply_threshold: Minimum match score to apply
            dry_run: Whether to actually submit applications
            delay_between_jobs: Seconds to wait between applications
            
        Returns:
            List of application results
        """
        results = []
        
        print(f"🔄 Processing {len(job_data)} job applications...")
        
        for i, job in enumerate(job_data, 1):
            print(f"\n{'='*60}")
            print(f"🔢 Processing job {i}/{len(job_data)}")
            print(f"🔗 URL: {job['url']}")
            print(f"{'='*60}")
            
            result = self.process_complete_application(
                job_url=job['url'],
                job_description=job['description'],
                apply_threshold=apply_threshold,
                dry_run=dry_run
            )
            
            results.append(result)
            
            # Add delay between jobs (be respectful to LinkedIn)
            if i < len(job_data):
                print(f"⏳ Waiting {delay_between_jobs}s before next job...")
                time.sleep(delay_between_jobs)
        
        # Summary
        successful = sum(1 for r in results if r["success"])
        print(f"\n📊 BATCH RESULTS:")
        print(f"✅ Successful: {successful}/{len(job_data)}")
        print(f"❌ Failed: {len(job_data) - successful}/{len(job_data)}")
        
        return results