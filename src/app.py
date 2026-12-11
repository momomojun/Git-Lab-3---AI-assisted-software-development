"""Application orchestration for prompt selection and model inference."""

from collections.abc import Callable

from .model import generate_text
from .prompts import prompt_v1, prompt_v2, prompt_v3

PromptBuilder = Callable[[str], str]
PROMPT_BUILDERS: dict[str, PromptBuilder] = {
    "v1": prompt_v1,
    "v2": prompt_v2,
    "v3": prompt_v3,
}


def analyze_issue(issue: str, prompt_version: str) -> str:
    """Build the selected prompt for an issue and return the model response."""
    builder = PROMPT_BUILDERS.get(prompt_version)
    if builder is None:
        raise ValueError(
            f"unknown prompt version: {prompt_version!r}; "
            f"choose one of {', '.join(PROMPT_BUILDERS)}"
        )
    prompt = builder(issue)
    return generate_text(prompt)
