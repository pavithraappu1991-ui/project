"""Automation package for web-based job application submission."""

from .web_automator import LinkedInAutomator
from .screening_handler import ScreeningQuestionHandler
from .coordinator import LinkedInApplicationCoordinator

__all__ = [
    "LinkedInAutomator",
    "ScreeningQuestionHandler", 
    "LinkedInApplicationCoordinator"
]