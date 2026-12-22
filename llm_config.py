"""
llm_config.py
=============
One place to choose the Claude model used by every agent and every DeepEval judge.

Reads ANTHROPIC_API_KEY from the environment (or .env, via python-dotenv). Set
MODEL_NAME in .env to try a different model without editing code.
"""
import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

MODEL_NAME = os.getenv("MODEL_NAME", "claude-haiku-5-5")

# Room for the model's (always-on) thinking plus its reply.
MAX_TOKENS = 16000


def anthropic_api_key() -> str:
    """The Anthropic API key from ANTHROPIC_API_KEY. Never log or print it."""
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set. Add it to .env (see .env.example).")
    return key


def make_client():
    """Anthropic SDK client for code that calls the Messages API directly."""
    import anthropic
    return anthropic.Anthropic(api_key=anthropic_api_key())


def make_chat_model():
    """LangChain chat model for the create_agent() agents."""
    from langchain_anthropic import ChatAnthropic
    return ChatAnthropic(model=MODEL_NAME, api_key=anthropic_api_key(), max_tokens=MAX_TOKENS)


@lru_cache(maxsize=1)
def make_judge():
    """The one DeepEval judge. Pass it as model=... to every metric and to Synthesizer."""
    import copy
    from deepeval.models import AnthropicModel
    judge = AnthropicModel(model=MODEL_NAME, api_key=anthropic_api_key())
    # DeepEval has no capability entry for newer Claude models, so it would ask for
    # JSON as plain text and parse it, and the judge sometimes drops a required
    # field (e.g. "score"). Turn on the API's structured outputs so every reply
    # matches the metric's schema. DeepEval falls back to text if the API refuses.
    judge.model_data = copy.copy(judge.model_data)
    judge.model_data.supports_structured_outputs = True
    return judge
