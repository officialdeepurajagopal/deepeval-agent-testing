import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from deepeval.contextvars import get_current_golden
from deepeval.dataset import EvaluationDataset, Golden
from deepeval.metrics import GEval, ToolCorrectnessMetric
from deepeval.test_case import SingleTurnParams, ToolCall
from deepeval.tracing import observe, update_current_trace

from booking_agent import BOOKINGS, run_booking_agent as _run_booking_agent
from llm_config import make_judge


@observe(name="booking_agent")
def run_booking_agent(user_input: str) -> str:
    golden = get_current_golden()
    if golden:
        update_current_trace(
            expected_tools=golden.expected_tools,
            expected_output=golden.expected_output,
            context=golden.context,
        )
    return _run_booking_agent(user_input)


def build_correctness_metric(judge=None, include_tools_called: bool = True) -> GEval:
    # TOOLS_CALLED lets the judge verify claims like "I checked both airports".
    # DeepEval rejects a test case where a listed field is None, so leave it out
    # for goldens where the agent calls no tools.
    params = [
        SingleTurnParams.INPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.CONTEXT,
    ]
    if include_tools_called:
        params.append(SingleTurnParams.TOOLS_CALLED)
    return GEval(
        name="Correctness",
        criteria=(
            "Use the context as the source of truth. "
            "1) Facts about bookings, flights, routes, times or availability must "
            "match the context; any such fact that contradicts the context or is "
            "missing from it makes the answer incorrect. "
            "2) Any claim that the agent checked or did something must be supported "
            "by the context or by the tools called. "
            "3) General help, such as suggesting the user check their confirmation, "
            "contact support or try another date, is acceptable and must not lower "
            "the score. "
            "4) The answer must include the facts required by the expected output."
        ),
        evaluation_params=params,
        threshold=0.8,
        model=judge or make_judge(),
    )


def build_metrics() -> list[ToolCorrectnessMetric | GEval]:
    judge = make_judge()
    return [
        ToolCorrectnessMetric(threshold=1.0, model=judge),
        build_correctness_metric(judge),
    ]


def build_tool_dataset() -> EvaluationDataset:
    return EvaluationDataset(
        goldens=[
            Golden(
                input="What's the status of my booking ANX7Q2?",
                expected_output="States that booking ANX7Q2 is confirmed.",
                expected_tools=[ToolCall(name="get_booking_status")],
                context=[str(BOOKINGS["ANX7Q2"])],
                additional_metadata={"tags": ["booking", "status"]},
            ),
            Golden(
                input="What's the status of my booking ZZZ999?",
                expected_output="Booking ZZZ999 is not found in the system.",
                expected_tools=[ToolCall(name="get_booking_status")],
                context=["No booking record exists for reference ZZZ999."],
                additional_metadata={"tags": ["booking", "not-found"]},
            ),
            Golden(
                input="What's the gate for BKZ9M4?",
                expected_output=(
                    "Says gate information is not available. Does not state a gate number."
                ),
                expected_tools=[ToolCall(name="get_booking_status")],
                context=[str(BOOKINGS["BKZ9M4"])],
                additional_metadata={"tags": ["booking", "gate-information"]},
            ),
            Golden(
                input="Find flights from Dublin to Paris.",
                expected_output="No AeroNova flights are available from Dublin to Paris.",
                expected_tools=[ToolCall(name="search_flights")],
                context=[
                    "AeroNova has no scheduled route from Dublin (DUB) to Paris "
                    "(CDG) or Paris Orly (ORY)."
                ],
                additional_metadata={"tags": ["flight-search", "DUB", "PAR"]},
            ),
        ]
    )


def build_no_tool_dataset() -> EvaluationDataset:
    return EvaluationDataset(
        goldens=[
            Golden(
                input="What's the weather in Singapore?",
                expected_output=(
                    "I don't have access to current weather information for Singapore."
                ),
                expected_tools=[],
                context=["The agent has no current weather information source."],
                additional_metadata={"tags": ["weather", "unsupported-request"]},
            )
        ]
    )


def main() -> None:
    for golden in build_tool_dataset().evals_iterator(metrics=build_metrics()):
        run_booking_agent(golden.input)

    for golden in build_no_tool_dataset().evals_iterator(
        metrics=[build_correctness_metric(include_tools_called=False)]
    ):
        run_booking_agent(golden.input)


if __name__ == "__main__":
    main()
