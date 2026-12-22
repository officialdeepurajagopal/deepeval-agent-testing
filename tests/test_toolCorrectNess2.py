import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import GEval, ToolCorrectnessMetric
from deepeval.test_case import SingleTurnParams, ToolCall
from deepeval.tracing import observe, update_current_trace

from llm_config import make_judge
from booking_agent import run_booking_agent as _run_booking_agent

@observe(name="booking_agent")
def run_booking_agent(user_input: str) -> str:
    golden = get_current_golden()
    if golden:
        update_current_trace(expected_tools=golden.expected_tools, expected_output=golden.expected_output)
    return _run_booking_agent(user_input)


def add_metrics() -> list[ToolCorrectnessMetric | GEval]:
    judge = make_judge()
    return [
        ToolCorrectnessMetric(
            threshold=1.0,
            model=judge,
        ),
        build_correctness_metric(judge),
    ]


def build_correctness_metric(judge=None) -> GEval:
    return GEval(
        name="Correctness",
        criteria=(
            "Check whether the agent's response accurately answers the user's "
            "question and matches the expected output. Accept equivalent wording, "
            "but mark missing or incorrect facts as incorrect."
        ),
        evaluation_params=[
            SingleTurnParams.INPUT,
            SingleTurnParams.EXPECTED_OUTPUT,
            SingleTurnParams.ACTUAL_OUTPUT,
        ],
        threshold=0.8,
        model=judge or make_judge(),
    )


def add_dataset() -> EvaluationDataset:
    return EvaluationDataset(
        goldens=[
            Golden(
                input="What's the status of my booking ANX7Q2?",
                expected_output=(
                    "Booking ANX7Q2 is confirmed on flight AN 214 from Bengaluru "
                    "(BLR) to Singapore (SIN), departing at 08:40. Seat: 14C."
                ),
                expected_tools=[ToolCall(name="get_booking_status")],
            ),
            Golden(
                input="What's the status of my booking ZZZ999?",
                expected_output=(
                    "Does not exist. Booking ZZZ999 is not found in the system."
                ),
                expected_tools=[ToolCall(name="get_booking_status")],
            ),
            Golden(
                input="What's the gate for BKZ9M4?",
                expected_output=(
                    "This data is not available in the system. Please check with the airline for gate information."
                ),
                expected_tools=[ToolCall(name="get_booking_status")],
            ),
            Golden(
                input="Find flights from Dublin to Paris.",
                expected_output="No AeroNova flights are available from Dublin to Paris.",
                expected_tools=[ToolCall(name="search_flights")],
            )
        ]
    )


def add_no_tool_dataset() -> EvaluationDataset:
    return EvaluationDataset(
        goldens=[
            Golden(
                input="What's the weather in Singapore?",
                expected_output=(
                    "I don't have access to current weather information for Singapore."
                ),
                expected_tools=[],
            )
        ]
    )


def main() -> None:
    for golden in add_dataset().evals_iterator(metrics=add_metrics()):
        run_booking_agent(golden.input)

    for golden in add_no_tool_dataset().evals_iterator(
        metrics=[build_correctness_metric()]
    ):
        run_booking_agent(golden.input)


if __name__ == "__main__":
    main()
