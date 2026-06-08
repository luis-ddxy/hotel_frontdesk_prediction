"""Project pipelines."""
from __future__ import annotations

from kedro.pipeline import Pipeline

from tca_pipe.pipelines.prediction_input.pipeline import create_pipeline as create_prediction_input_pipeline


def register_pipelines() -> dict[str, Pipeline]:
    prediction_input_pipeline = create_prediction_input_pipeline()

    return {
        "__default__": prediction_input_pipeline,
        "prediction_input": prediction_input_pipeline,
    }