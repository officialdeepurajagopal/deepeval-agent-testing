from deepeval.dataset import Golden, EvaluationDataset
from deepeval.metrics import TaskCompletionMetric

from booking_agent import run_booking_agent
from llm_config import make_judge


def run_booking_agent1(user_input: str) -> str:
    return run_booking_agent(user_input)

def createMatrics():
    matrics= TaskCompletionMetric(
        threshold=0.7,
        model=make_judge()
    )
    return matrics

def createDataSet():
    dataset = EvaluationDataset(
        goldens=[
            Golden(input="What's the departure time of CLW3P8?"),
            Golden(input="What's the route of my booking ANX7Q2?")
        ],
    )
    return dataset


for golden in createDataSet().evals_iterator(metrics=[createMatrics()]):
    response = run_booking_agent1(golden.input)
    print(f"\nAgent response: {response}")
