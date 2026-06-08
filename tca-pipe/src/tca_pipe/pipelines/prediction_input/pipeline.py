from kedro.pipeline import Pipeline, node

from .nodes import (
    clean_ops_data,
    calculate_expected_flow,
    calculate_actual_flow,
    hourly_flow,
    create_cluster_feature,
    create_model_input_base,
    add_calendar_engineered_features,
    create_sarima_predictions,
    calculate_sarima_residuals,
    create_residual_features,
    create_lightgbm_input_table,
    train_predict_lightgbm_residuals,
    create_final_predictions,
)


def create_pipeline(**kwargs) -> Pipeline:
    return Pipeline(
        [
            node(
                func=clean_ops_data,
                inputs=[
                    "hothsp",
                    "params:cleaning.cutoff_hour",
                    "params:cleaning.random_seed",
                ],
                outputs="clean_ops_data",
                name="clean_ops_data_node",
            ),
            node(
                func=calculate_expected_flow,
                inputs=[
                    "clean_ops_data",
                    "params:flow.start_date",
                    "params:flow.end_date",
                ],
                outputs="expected_flow",
                name="calculate_expected_flow_node",
            ),
            node(
                func=calculate_actual_flow,
                inputs=[
                    "clean_ops_data",
                    "params:flow.start_date",
                    "params:flow.end_date",
                ],
                outputs="actual_flow",
                name="calculate_actual_flow_node",
            ),

            node(
                func=hourly_flow,
                inputs=[
                    "clean_ops_data",
                    "params:flow.start_date",
                    "params:flow.end_date",
                ],
                outputs="hourly_flow",
                name="calculate_hourly_flow_node",
            ),

            node(
                func=create_cluster_feature,
                inputs=[
                    "hourly_flow",
                    "actual_flow",
                    "params:clustering.cut_height",
                ],
                outputs="cluster_feature",
                name="create_cluster_feature_node",
            ),

            node(
                func=create_model_input_base,
                inputs=[
                    "hourly_flow",
                    "expected_flow",
                    "cluster_feature",
                ],
                outputs="model_input_base",
                name="create_model_input_base_node",
            ),
            
            node(
                func=add_calendar_engineered_features,
                inputs="model_input_base",
                outputs="model_input_features_base",
                name="add_calendar_engineered_features_node",
            ),

            node(
                func=create_sarima_predictions,
                inputs=[
                    "model_input_features_base",
                    "params:sarima.train_start_date",
                    "params:sarima.train_end_date",
                    "params:sarima.prediction_end_date",
                    "params:models.sarima_model_path",
                    "params:models.retrain",
                ],
                outputs="sarima_predictions",
                name="create_sarima_predictions_node",
            ),

            node(
                func=calculate_sarima_residuals,
                inputs=[
                    "model_input_features_base",
                    "sarima_predictions",
                ],
                outputs="sarima_residuals",
                name="calculate_sarima_residuals_node",
            ),

            node(
                func=create_residual_features,
                inputs="sarima_residuals",
                outputs="residual_features",
                name="create_residual_features_node",
            ),

            node(
                func=create_lightgbm_input_table,
                inputs=[
                    "model_input_features_base",
                    "sarima_predictions",
                    "residual_features",
                    "sarima_residuals",
                ],
                outputs="lightgbm_input_table",
                name="create_lightgbm_input_table_node",
            ),

            node(
                func=train_predict_lightgbm_residuals,
                inputs=[
                    "lightgbm_input_table",
                    "params:lightgbm.train_end_date",
                    "params:lightgbm.prediction_start_date",
                    "params:lightgbm.prediction_end_date",
                    "params:models.lightgbm_model_path",
                    "params:models.retrain",
                ],
                outputs="lightgbm_predictions",
                name="train_predict_lightgbm_residuals_node",
            ),

            node(
                func=create_final_predictions,
                inputs="lightgbm_predictions",
                outputs="final_predictions",
                name="create_final_predictions_node",
            ),
        ]
    )