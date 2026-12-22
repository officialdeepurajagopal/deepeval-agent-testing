from deepeval.evaluate import assert_test
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams

from llm_config import make_judge


def test_correctness():
    correctness_metric = GEval(
        name = "Correctness",
        criteria="Evaluate the agents response and don't look for exact words, but make sure that the response summary matches what's in the expected results no matter what words used to represent it. If the response is missing any information or has incorrect information, mark it as incorrect.",
        evaluation_params=[SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT],
        model=make_judge(),
        threshold=0.8,
    )

    test_case = LLMTestCase(
        input = "What's the status of my booking ANX7Q2?",
        expected_output="Your booking with reference ANX7Q2 has been confirmed",
        actual_output="Booking reference ANX7Q2 is confirmed."
    )

    assert_test(test_case, [correctness_metric])