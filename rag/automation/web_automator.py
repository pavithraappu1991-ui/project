"""
Web automation for LinkedIn job applications using Selenium/Playwright.
"""

import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import tempfile
import json

try:
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.chrome.options import Options
    from selenium.common.exceptions import TimeoutException, NoSuchElementException
    SELENIUM_AVAILABLE = True
except ImportError:
    SELENIUM_AVAILABLE = False

try:
    from playwright.sync_api import sync_playwright, Page, Browser
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False


class LinkedInAutomator:
    """Handles LinkedIn job application automation."""
    
    def __init__(self, 
                 automation_type: str = "selenium",
                 headless: bool = False,
                 user_data_dir: Optional[str] = None):
        """Initialize the LinkedIn automator.
        
        Args:
            automation_type: Either "selenium" or "playwright"
            headless: Whether to run browser in headless mode
            user_data_dir: Chrome user data directory for session persistence
        """
        self.automation_type = automation_type.lower()
        self.headless = headless
        self.user_data_dir = user_data_dir
        
        self.driver = None
        self.playwright = None
        self.browser = None
        self.page = None
        
        # Check dependencies
        if self.automation_type == "selenium" and not SELENIUM_AVAILABLE:
            raise ImportError("Selenium not installed. Run: pip install selenium")
        elif self.automation_type == "playwright" and not PLAYWRIGHT_AVAILABLE:
            raise ImportError("Playwright not installed. Run: pip install playwright")
        
        print(f"🤖 LinkedIn Automator initialized with {self.automation_type}")
    
    def start_browser(self) -> bool:
        """Start the browser session.
        
        Returns:
            True if browser started successfully
        """
        try:
            if self.automation_type == "selenium":
                return self._start_selenium()
            elif self.automation_type == "playwright":
                return self._start_playwright()
            else:
                raise ValueError(f"Unsupported automation type: {self.automation_type}")
        except Exception as e:
            print(f"❌ Failed to start browser: {e}")
            return False
    
    def _start_selenium(self) -> bool:
        """Start Selenium WebDriver."""
        try:
            options = Options()
            
            if self.headless:
                options.add_argument("--headless")
            
            # User data directory for session persistence
            if self.user_data_dir:
                options.add_argument(f"--user-data-dir={self.user_data_dir}")
            
            # Additional Chrome options
            options.add_argument("--no-sandbox")
            options.add_argument("--disable-dev-shm-usage")
            options.add_argument("--disable-blink-features=AutomationControlled")
            options.add_experimental_option("excludeSwitches", ["enable-automation"])
            options.add_experimental_option('useAutomationExtension', False)
            
            self.driver = webdriver.Chrome(options=options)
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            
            print("✅ Selenium WebDriver started")
            return True
            
        except Exception as e:
            print(f"❌ Selenium startup failed: {e}")
            return False
    
    def _start_playwright(self) -> bool:
        """Start Playwright browser."""
        try:
            self.playwright = sync_playwright().start()
            
            # Browser options
            launch_options = {
                "headless": self.headless,
                "args": ["--no-sandbox", "--disable-dev-shm-usage"]
            }
            
            if self.user_data_dir:
                context_options = {"user_data_dir": self.user_data_dir}
                self.browser = self.playwright.chromium.launch_persistent_context(
                    self.user_data_dir, 
                    **launch_options
                )
                self.page = self.browser.new_page()
            else:
                self.browser = self.playwright.chromium.launch(**launch_options)
                context = self.browser.new_context()
                self.page = context.new_page()
            
            print("✅ Playwright browser started")
            return True
            
        except Exception as e:
            print(f"❌ Playwright startup failed: {e}")
            return False
    
    def navigate_to_job(self, job_url: str) -> bool:
        """Navigate to a LinkedIn job posting.
        
        Args:
            job_url: LinkedIn job URL
            
        Returns:
            True if navigation successful
        """
        try:
            print(f"🔗 Navigating to job: {job_url}")
            
            if self.automation_type == "selenium":
                self.driver.get(job_url)
                return self._wait_for_page_load_selenium()
            elif self.automation_type == "playwright":
                self.page.goto(job_url, wait_until="networkidle")
                return True
                
        except Exception as e:
            print(f"❌ Navigation failed: {e}")
            return False
    
    def is_logged_in(self) -> bool:
        """Check if user is logged into LinkedIn.
        
        Returns:
            True if logged in
        """
        try:
            if self.automation_type == "selenium":
                # Check for profile dropdown or feed elements
                profile_selectors = [
                    "[data-control-name='identity_welcome_message']",
                    ".global-nav__me",
                    ".feed-identity-module"
                ]
                
                for selector in profile_selectors:
                    try:
                        element = WebDriverWait(self.driver, 3).until(
                            EC.presence_of_element_located((By.CSS_SELECTOR, selector))
                        )
                        if element:
                            print("✅ User is logged in")
                            return True
                    except TimeoutException:
                        continue
                
                return False
                
            elif self.automation_type == "playwright":
                # Check for LinkedIn profile indicators
                profile_selectors = [
                    "[data-control-name='identity_welcome_message']",
                    ".global-nav__me",
                    ".feed-identity-module"
                ]
                
                for selector in profile_selectors:
                    if self.page.is_visible(selector):
                        print("✅ User is logged in")
                        return True
                
                return False
                
        except Exception as e:
            print(f"❌ Login check failed: {e}")
            return False
    
    def find_apply_button(self) -> bool:
        """Find and check if Easy Apply button is available.
        
        Returns:
            True if Easy Apply button found
        """
        try:
            if self.automation_type == "selenium":
                apply_selectors = [
                    ".jobs-s-apply button[data-control-name='jobdetails_topcard_inapply']",
                    ".jobs-apply-button--top-card",
                    "button[aria-label*='Easy Apply']"
                ]
                
                for selector in apply_selectors:
                    try:
                        button = WebDriverWait(self.driver, 5).until(
                            EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                        )
                        if button and "easy apply" in button.text.lower():
                            print("✅ Easy Apply button found")
                            return True
                    except TimeoutException:
                        continue
                
                return False
                
            elif self.automation_type == "playwright":
                apply_selectors = [
                    ".jobs-s-apply button[data-control-name='jobdetails_topcard_inapply']",
                    ".jobs-apply-button--top-card",
                    "button:has-text('Easy Apply')"
                ]
                
                for selector in apply_selectors:
                    if self.page.is_visible(selector):
                        print("✅ Easy Apply button found")
                        return True
                
                return False
                
        except Exception as e:
            print(f"❌ Apply button search failed: {e}")
            return False
    
    def start_application(self) -> bool:
        """Click the Easy Apply button to start application process.
        
        Returns:
            True if application started successfully
        """
        try:
            if self.automation_type == "selenium":
                apply_selectors = [
                    ".jobs-s-apply button[data-control-name='jobdetails_topcard_inapply']",
                    ".jobs-apply-button--top-card",
                    "button[aria-label*='Easy Apply']"
                ]
                
                for selector in apply_selectors:
                    try:
                        button = WebDriverWait(self.driver, 5).until(
                            EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                        )
                        if button and "easy apply" in button.text.lower():
                            button.click()
                            print("✅ Easy Apply clicked")
                            time.sleep(2)  # Wait for modal to load
                            return True
                    except TimeoutException:
                        continue
                        
            elif self.automation_type == "playwright":
                apply_selectors = [
                    ".jobs-s-apply button[data-control-name='jobdetails_topcard_inapply']",
                    ".jobs-apply-button--top-card",
                    "button:has-text('Easy Apply')"
                ]
                
                for selector in apply_selectors:
                    if self.page.is_visible(selector):
                        self.page.click(selector)
                        print("✅ Easy Apply clicked")
                        self.page.wait_for_timeout(2000)  # Wait for modal
                        return True
            
            print("❌ Could not find or click Easy Apply button")
            return False
            
        except Exception as e:
            print(f"❌ Failed to start application: {e}")
            return False
    
    def upload_resume(self, resume_path: str) -> bool:
        """Upload resume to the application form.
        
        Args:
            resume_path: Path to the resume PDF file
            
        Returns:
            True if upload successful
        """
        try:
            resume_file = Path(resume_path)
            if not resume_file.exists():
                print(f"❌ Resume file not found: {resume_path}")
                return False
            
            if self.automation_type == "selenium":
                # LinkedIn resume upload selectors
                upload_selectors = [
                    "input[type='file'][name='file']",
                    "input[type='file'][accept*='pdf']",
                    ".jobs-document-upload-redesign-card__upload-btn input[type='file']"
                ]
                
                for selector in upload_selectors:
                    try:
                        upload_input = self.driver.find_element(By.CSS_SELECTOR, selector)
                        upload_input.send_keys(str(resume_file.absolute()))
                        print("✅ Resume uploaded")
                        time.sleep(3)  # Wait for upload
                        return True
                    except NoSuchElementException:
                        continue
                        
            elif self.automation_type == "playwright":
                upload_selectors = [
                    "input[type='file'][name='file']",
                    "input[type='file'][accept*='pdf']",
                    ".jobs-document-upload-redesign-card__upload-btn input[type='file']"
                ]
                
                for selector in upload_selectors:
                    if self.page.is_visible(selector):
                        self.page.set_input_files(selector, str(resume_file.absolute()))
                        print("✅ Resume uploaded")
                        self.page.wait_for_timeout(3000)  # Wait for upload
                        return True
            
            print("❌ Could not find resume upload field")
            return False
            
        except Exception as e:
            print(f"❌ Resume upload failed: {e}")
            return False
    
    def fill_cover_letter(self, cover_letter_text: str) -> bool:
        """Fill cover letter in the application form.
        
        Args:
            cover_letter_text: Cover letter content
            
        Returns:
            True if cover letter filled successfully
        """
        try:
            if self.automation_type == "selenium":
                # Cover letter field selectors
                cover_letter_selectors = [
                    "textarea[name='coverLetter']",
                    "textarea[aria-label*='cover letter']",
                    ".jobs-easy-apply-form-element textarea"
                ]
                
                for selector in cover_letter_selectors:
                    try:
                        textarea = WebDriverWait(self.driver, 5).until(
                            EC.presence_of_element_located((By.CSS_SELECTOR, selector))
                        )
                        if textarea:
                            textarea.clear()
                            textarea.send_keys(cover_letter_text)
                            print("✅ Cover letter filled")
                            return True
                    except TimeoutException:
                        continue
                        
            elif self.automation_type == "playwright":
                cover_letter_selectors = [
                    "textarea[name='coverLetter']",
                    "textarea[aria-label*='cover letter']",
                    ".jobs-easy-apply-form-element textarea"
                ]
                
                for selector in cover_letter_selectors:
                    if self.page.is_visible(selector):
                        self.page.fill(selector, cover_letter_text)
                        print("✅ Cover letter filled")
                        return True
            
            print("⚠️ Cover letter field not found (may be optional)")
            return True  # Not finding cover letter field is often OK
            
        except Exception as e:
            print(f"❌ Cover letter fill failed: {e}")
            return False
    
    def get_screening_questions(self) -> List[Dict[str, str]]:
        """Extract screening questions from the application form.
        
        Returns:
            List of screening questions with their selectors
        """
        questions = []
        
        try:
            if self.automation_type == "selenium":
                # Common LinkedIn screening question patterns
                question_containers = self.driver.find_elements(
                    By.CSS_SELECTOR, 
                    ".jobs-easy-apply-form-element, .fb-form-element"
                )
                
                for container in question_containers:
                    try:
                        # Look for question text
                        question_elem = container.find_element(
                            By.CSS_SELECTOR, 
                            "label, .fb-form-element__label, h3"
                        )
                        question_text = question_elem.text.strip()
                        
                        # Look for input field
                        input_elem = None
                        input_selectors = [
                            "textarea", "input[type='text']", "select"
                        ]
                        
                        for inp_sel in input_selectors:
                            try:
                                input_elem = container.find_element(By.CSS_SELECTOR, inp_sel)
                                break
                            except NoSuchElementException:
                                continue
                        
                        if question_text and input_elem:
                            questions.append({
                                "question": question_text,
                                "selector": self._get_element_selector(input_elem),
                                "type": input_elem.tag_name
                            })
                            
                    except NoSuchElementException:
                        continue
                        
            elif self.automation_type == "playwright":
                # Get all form elements that might contain questions
                form_elements = self.page.locator(".jobs-easy-apply-form-element, .fb-form-element").all()
                
                for element in form_elements:
                    try:
                        # Look for question text
                        question_text = ""
                        label_selectors = ["label", ".fb-form-element__label", "h3"]
                        
                        for label_sel in label_selectors:
                            if element.locator(label_sel).is_visible():
                                question_text = element.locator(label_sel).text_content().strip()
                                break
                        
                        # Look for input field
                        input_selector = ""
                        input_selectors = ["textarea", "input[type='text']", "select"]
                        
                        for inp_sel in input_selectors:
                            if element.locator(inp_sel).is_visible():
                                input_selector = inp_sel
                                break
                        
                        if question_text and input_selector:
                            questions.append({
                                "question": question_text,
                                "selector": input_selector,
                                "type": input_selector.split("[")[0]
                            })
                            
                    except Exception:
                        continue
            
            print(f"✅ Found {len(questions)} screening questions")
            return questions
            
        except Exception as e:
            print(f"❌ Failed to extract screening questions: {e}")
            return []
    
    def answer_screening_question(self, selector: str, answer: str, input_type: str = "input") -> bool:
        """Fill in a screening question answer.
        
        Args:
            selector: CSS selector for the input field
            answer: Answer text to fill in
            input_type: Type of input field (input, textarea, select)
            
        Returns:
            True if answer filled successfully
        """
        try:
            if self.automation_type == "selenium":
                element = WebDriverWait(self.driver, 5).until(
                    EC.presence_of_element_located((By.CSS_SELECTOR, selector))
                )
                
                if input_type in ["input", "textarea"]:
                    element.clear()
                    element.send_keys(answer)
                elif input_type == "select":
                    # For select dropdowns, find option that matches answer
                    from selenium.webdriver.support.ui import Select
                    select = Select(element)
                    # Try to find matching option by text
                    for option in select.options:
                        if answer.lower() in option.text.lower():
                            select.select_by_visible_text(option.text)
                            break
                
                print(f"✅ Answered screening question with: {answer[:50]}...")
                return True
                
            elif self.automation_type == "playwright":
                if input_type in ["input", "textarea"]:
                    self.page.fill(selector, answer)
                elif input_type == "select":
                    # For select, try to match option text
                    options = self.page.locator(f"{selector} option").all()
                    for option in options:
                        option_text = option.text_content()
                        if answer.lower() in option_text.lower():
                            self.page.select_option(selector, option_text)
                            break
                
                print(f"✅ Answered screening question with: {answer[:50]}...")
                return True
                
        except Exception as e:
            print(f"❌ Failed to answer screening question: {e}")
            return False
    
    def submit_application(self) -> bool:
        """Submit the job application.
        
        Returns:
            True if submission successful
        """
        try:
            if self.automation_type == "selenium":
                submit_selectors = [
                    "button[aria-label='Submit application']",
                    "button[data-control-name='continue_unify']",
                    ".jobs-easy-apply-footer button[type='submit']"
                ]
                
                for selector in submit_selectors:
                    try:
                        submit_btn = WebDriverWait(self.driver, 5).until(
                            EC.element_to_be_clickable((By.CSS_SELECTOR, selector))
                        )
                        if submit_btn:
                            submit_btn.click()
                            print("✅ Application submitted")
                            return True
                    except TimeoutException:
                        continue
                        
            elif self.automation_type == "playwright":
                submit_selectors = [
                    "button[aria-label='Submit application']",
                    "button[data-control-name='continue_unify']",
                    ".jobs-easy-apply-footer button[type='submit']"
                ]
                
                for selector in submit_selectors:
                    if self.page.is_visible(selector):
                        self.page.click(selector)
                        print("✅ Application submitted")
                        return True
            
            print("❌ Could not find submit button")
            return False
            
        except Exception as e:
            print(f"❌ Application submission failed: {e}")
            return False
    
    def close_browser(self):
        """Close the browser session."""
        try:
            if self.automation_type == "selenium" and self.driver:
                self.driver.quit()
                print("✅ Selenium browser closed")
            elif self.automation_type == "playwright":
                if self.browser:
                    self.browser.close()
                if self.playwright:
                    self.playwright.stop()
                print("✅ Playwright browser closed")
        except Exception as e:
            print(f"⚠️ Error closing browser: {e}")
    
    def _wait_for_page_load_selenium(self) -> bool:
        """Wait for page to load in Selenium."""
        try:
            WebDriverWait(self.driver, 10).until(
                lambda driver: driver.execute_script("return document.readyState") == "complete"
            )
            return True
        except TimeoutException:
            return False
    
    def _get_element_selector(self, element) -> str:
        """Generate a CSS selector for a Selenium element."""
        try:
            # Try to get a unique selector
            element_id = element.get_attribute('id')
            if element_id:
                return f"#{element_id}"
            
            element_name = element.get_attribute('name')
            if element_name:
                return f"[name='{element_name}']"
            
            # Fallback to tag name with index
            return element.tag_name
            
        except Exception:
            return element.tag_name