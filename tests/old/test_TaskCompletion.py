import os
import sys

# Allow running this file directly with `python tests/test_TaskCompletion.py`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import TaskCompletionMetric
from llm_config import make_judge
from deepeval.tracing import observe

from booking_agent import run_booking_agent as _run_booking_agent


# Wrap the agent in @observe so DeepEval creates a top-level trace.
# The agent's CallbackHandler attaches LLM + tool spans to it, so the
# TaskCompletion judge can see which tools were actually called.
@observe(name="booking_agent")
def run_booking_agent(user_input: str) -> str:
    return _run_booking_agent(user_input)


judge = make_judge()

def buildMetric():
           task_completion = TaskCompletionMetric(threshold=0.7, model=judge)
           return task_completion




def build_dataset():
    dataset = EvaluationDataset(
        goldens=[
             Golden(input="What's the departure time of CLW3P8?")
             # Golden(input="What's the route of my booking ANX7Q2?"),
             # Golden(input="What's the date of my booking ANX7Q2?"),
             # Golden(input="What's the fare_class of my booking BKZ9M4?"),
             # Golden(input="What's the fare class of my booking CLW3P8?")
        ]
    )
    return dataset



for golden in build_dataset().evals_iterator(metrics=[buildMetric()]):
    response = run_booking_agent(golden.input)
    print(f"\nAgent response: {response}")
