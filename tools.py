"""
tools.py
--------
Tool definitions for the AutoStream agent.

Currently includes:
  - mock_lead_capture(): Simulates saving a lead to a CRM/backend
  - LeadCollector: Stateful class that gathers name, email, platform
    one field at a time across conversation turns
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# The mock lead capture tool (as specified)
# ─────────────────────────────────────────────

def mock_lead_capture(name: str, email: str, platform: str) -> str:
    """
    Simulates sending lead data to a backend CRM.

    In production, this would POST to your CRM API
    (HubSpot, Salesforce, a custom webhook, etc.)

    Args:
        name: Full name of the lead
        email: Email address of the lead
        platform: Creator platform (YouTube, Instagram, etc.)

    Returns:
        Confirmation string
    """
    logger.info(f"[TOOL] mock_lead_capture called → name={name}, email={email}, platform={platform}")

    # Simulate the API call
    print(f"\n{'='*50}")
    print(f"  ✅  Lead captured successfully!")
    print(f"  Name:     {name}")
    print(f"  Email:    {email}")
    print(f"  Platform: {platform}")
    print(f"{'='*50}\n")

    return f"Lead captured successfully: {name}, {email}, {platform}"


# ─────────────────────────────────────────────
# Lead collection state machine
# ─────────────────────────────────────────────

@dataclass
class LeadData:
    """Holds partially or fully collected lead information."""
    name: Optional[str] = None
    email: Optional[str] = None
    platform: Optional[str] = None

    def is_complete(self) -> bool:
        """Returns True when all three fields are collected."""
        return all([self.name, self.email, self.platform])

    def missing_fields(self) -> list:
        """Returns list of field names that still need to be collected."""
        missing = []
        if not self.name:
            missing.append("name")
        if not self.email:
            missing.append("email")
        if not self.platform:
            missing.append("platform")
        return missing


# Known creator platforms for fuzzy matching
KNOWN_PLATFORMS = [
    "YouTube", "Instagram", "TikTok", "Twitter", "X",
    "Facebook", "LinkedIn", "Twitch", "Snapchat", "Pinterest",
    "Reddit", "Discord", "Patreon", "Substack"
]

# Simple email validation regex
EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}$")


def extract_email(text: str) -> Optional[str]:
    """Tries to extract an email address from free-form text."""
    # Look for anything that matches an email pattern
    match = re.search(r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}", text)
    return match.group(0) if match else None


def extract_platform(text: str) -> Optional[str]:
    """Tries to match a known platform in the user's message."""
    text_lower = text.lower()
    for p in KNOWN_PLATFORMS:
        if p.lower() in text_lower:
            return p
    return None


def next_lead_question(lead: LeadData) -> str:
    """
    Returns the next question the agent should ask
    based on what lead data is still missing.
    """
    if not lead.name:
        return "What's your full name?"
    if not lead.email:
        return "What's your email address?"
    if not lead.platform:
        return "Which creator platform do you primarily use? (e.g., YouTube, Instagram, TikTok)"
    return ""  # All collected
