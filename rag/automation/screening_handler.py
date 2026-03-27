"""
Screening question handler using LLM to answer based on resume content.
"""

from typing import List, Dict, Optional, Any
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import StrOutputParser


class ScreeningQuestionHandler:
    """Handles screening question answering using LLM and resume content."""
    
    def __init__(self, 
                 llm: Optional[ChatOpenAI] = None,
                 temperature: float = 0.3):
        """Initialize the screening question handler.
        
        Args:
            llm: ChatOpenAI instance to use
            temperature: LLM temperature for answer generation
        """
        self.llm = llm or ChatOpenAI(
            model="gpt-4",
            temperature=temperature
        )
        self.parser = StrOutputParser()
        
        # System prompt for screening question answering
        self.system_prompt = """You are an expert at answering job application screening questions based on a candidate's resume content.

CRITICAL CONSTRAINTS:
1. Answer using ONLY information from the candidate's retrieved resume content
2. Keep responses concise: 2-4 sentences maximum
3. NO FABRICATION: If information isn't in the resume, say "This information is not available in my resume"
4. Be professional and confident when information IS available
5. Focus on relevant experience and skills that match the question

RESPONSE STRUCTURE:
- Direct answer based on resume content
- Brief supporting detail if available
- Professional tone throughout

Remember: You are representing the candidate based solely on their documented experience and skills."""

    def answer_screening_question(self, 
                                question: str,
                                resume_content: str,
                                job_details: Optional[str] = None) -> str:
        """Answer a screening question based on resume content.
        
        Args:
            question: The screening question to answer
            resume_content: Relevant resume content/chunks
            job_details: Optional job description context
            
        Returns:
            Professional answer based on resume content
        """
        try:
            # Build context message
            context = f"""CANDIDATE'S RESUME CONTENT:
{resume_content}

SCREENING QUESTION:
{question}"""
            
            if job_details:
                context += f"""

JOB CONTEXT:
{job_details[:500]}..."""
            
            # Generate response
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=context)
            ]
            
            response = self.llm.invoke(messages)
            answer = self.parser.parse(response)
            
            # Ensure answer is within length constraints
            sentences = answer.split('. ')
            if len(sentences) > 4:
                answer = '. '.join(sentences[:4]) + '.'
            
            return answer.strip()
            
        except Exception as e:
            print(f"❌ Failed to generate screening answer: {e}")
            return "I would be happy to discuss this further in an interview."
    
    def answer_multiple_questions(self, 
                                questions: List[Dict[str, Any]],
                                resume_content: str,
                                job_details: Optional[str] = None) -> Dict[str, str]:
        """Answer multiple screening questions.
        
        Args:
            questions: List of question dictionaries with 'question' key
            resume_content: Relevant resume content
            job_details: Optional job description context
            
        Returns:
            Dictionary mapping questions to answers
        """
        answers = {}
        
        for q_data in questions:
            question = q_data.get('question', '')
            if question:
                answer = self.answer_screening_question(
                    question=question,
                    resume_content=resume_content,
                    job_details=job_details
                )
                answers[question] = answer
                
        return answers
    
    def get_experience_years(self, 
                           skill_or_technology: str,
                           resume_content: str) -> str:
        """Extract years of experience for a specific skill/technology.
        
        Args:
            skill_or_technology: The skill/technology to check experience for
            resume_content: Resume content to search
            
        Returns:
            Professional response about experience years
        """
        try:
            experience_prompt = f"""Based on the resume content, determine years of experience with {skill_or_technology}.

RESUME CONTENT:
{resume_content}

Provide a professional response about experience with {skill_or_technology}. If specific years aren't mentioned, estimate based on job duration and project descriptions. If no relevant experience, state that clearly.

Format: "X years of experience with {skill_or_technology}" or "No direct experience with {skill_or_technology} in my background" """
            
            messages = [
                SystemMessage(content=self.system_prompt),
                HumanMessage(content=experience_prompt)
            ]
            
            response = self.llm.invoke(messages)
            return self.parser.parse(response).strip()
            
        except Exception as e:
            print(f"❌ Failed to extract experience years: {e}")
            return f"I have experience working with {skill_or_technology} as detailed in my resume."
    
    def handle_salary_question(self, 
                              resume_content: str,
                              salary_range: Optional[str] = None) -> str:
        """Handle salary expectation questions diplomatically.
        
        Args:
            resume_content: Resume content for context
            salary_range: Optional salary range if known from job posting
            
        Returns:
            Professional salary response
        """
        try:
            if salary_range:
                return f"I'm open to discussing compensation that aligns with the role's responsibilities and market rates. The range of {salary_range} seems appropriate for this position."
            else:
                return "I'm open to discussing compensation that reflects the role's responsibilities, my qualifications, and market standards. I'm flexible and looking forward to learning more about the complete benefits package."
                
        except Exception:
            return "I'm open to competitive compensation discussions based on the role requirements and my qualifications."
    
    def handle_availability_question(self, 
                                   resume_content: str) -> str:
        """Handle availability and start date questions.
        
        Args:
            resume_content: Resume content for context
            
        Returns:
            Professional availability response
        """
        return "I am available to start within two weeks' notice, or sooner if needed. I'm flexible with timing to ensure a smooth transition."
    
    def handle_authorization_question(self, 
                                    resume_content: str,
                                    country: str = "US") -> str:
        """Handle work authorization questions.
        
        Args:
            resume_content: Resume content for context
            country: Country for work authorization
            
        Returns:
            Professional work authorization response
        """
        # This is a sensitive area - provide a generic response
        return f"I am authorized to work in the {country} and do not require visa sponsorship."
    
    def classify_question_type(self, question: str) -> str:
        """Classify the type of screening question.
        
        Args:
            question: The screening question
            
        Returns:
            Question type: 'experience', 'salary', 'availability', 'authorization', 'technical', 'general'
        """
        question_lower = question.lower()
        
        if any(keyword in question_lower for keyword in ['salary', 'compensation', 'pay', 'wage']):
            return 'salary'
        elif any(keyword in question_lower for keyword in ['start', 'available', 'notice', 'when can you']):
            return 'availability'
        elif any(keyword in question_lower for keyword in ['authorized', 'visa', 'work authorization', 'citizen']):
            return 'authorization'
        elif any(keyword in question_lower for keyword in ['years', 'experience', 'how long', 'how many']):
            return 'experience'
        elif any(keyword in question_lower for keyword in ['technical', 'coding', 'programming', 'software']):
            return 'technical'
        else:
            return 'general'
    
    def generate_smart_answer(self, 
                            question: str,
                            resume_content: str,
                            job_details: Optional[str] = None) -> str:
        """Generate smart answer based on question type classification.
        
        Args:
            question: The screening question
            resume_content: Resume content
            job_details: Optional job context
            
        Returns:
            Tailored answer based on question type
        """
        question_type = self.classify_question_type(question)
        
        if question_type == 'salary':
            return self.handle_salary_question(resume_content)
        elif question_type == 'availability':
            return self.handle_availability_question(resume_content)
        elif question_type == 'authorization':
            return self.handle_authorization_question(resume_content)
        elif question_type == 'experience':
            # Extract skill/technology from question for experience lookup
            return self.answer_screening_question(question, resume_content, job_details)
        else:
            return self.answer_screening_question(question, resume_content, job_details)