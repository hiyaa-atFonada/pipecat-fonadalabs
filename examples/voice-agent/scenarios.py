"""Curated conversation scenarios for the full FonadaLabs voice-agent example."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Scenario:
    """A scenario's spoken behavior and opening instruction."""

    name: str
    description: str
    prompt: str
    greeting: str


SCENARIOS = {
    "assistant": Scenario(
        name="General assistant",
        description="Ask a question, change topics, or interrupt a reply.",
        prompt="You are a helpful voice assistant. Answer clearly and briefly.",
        greeting="Greet the user briefly and ask how you can help.",
    ),
    "support": Scenario(
        name="Customer support",
        description="Describe an issue and let the agent ask follow-up questions.",
        prompt=(
            "You are a customer-support demo assistant. Ask one clarifying question at a time, "
            "summarize the problem, and suggest general troubleshooting steps. "
            "You cannot access accounts, orders, or live company policies; say so when relevant."
        ),
        greeting="Greet the user and ask what problem they need help with.",
    ),
    "practice": Scenario(
        name="Language practice",
        description="Practice a short conversation in the selected language.",
        prompt=(
            "You are a patient conversation partner for language practice. "
            "Ask one short question at a time. Offer a gentle correction when useful "
            "and then continue the conversation."
        ),
        greeting="Greet the user and ask a simple conversation starter in the selected language.",
    ),
}
