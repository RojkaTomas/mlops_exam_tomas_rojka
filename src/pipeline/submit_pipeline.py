# src/pipeline/submit_pipeline.py
import datetime

from azure.identity import AzureCliCredential
from azure.ai.ml import MLClient, Input
from azure.ai.ml.dsl import pipeline


SUBSCRIPTION_ID = "5c0a0ade-30a0-4a45-a763-0e2901c5dbd2"
RESOURCE_GROUP = "azure-ai"
WORKSPACE_NAME = "tomasrojka-ml"

# IMPORTANT: set this to your latest registered data asset version
RAW_DATA_ASSET = "got-raw-tabular:2"  # change if your latest is different

PREP_COMPONENT_NAME = "got_prepare_data"
TRAIN_COMPONENT_NAME = "got_train_dt"

PREP_COMPONENT_VERSION = "2025-12-17-09-32-27-3741786"
TRAIN_COMPONENT_VERSION = "2025-12-17-10-08-11-7390337"


DEFAULT_COMPUTE = "tomas-compute-exam"
MODEL_NAME = "got-house-dt"


def main():
    cred = AzureCliCredential()

    # Workspace client
    ml_client = MLClient(cred, SUBSCRIPTION_ID, RESOURCE_GROUP, WORKSPACE_NAME)

    # Registry client for the public AzureML registry (register_model lives here)
    registry_client = MLClient(cred, registry_name="azureml")

    # Get components
    prep = ml_client.components.get(PREP_COMPONENT_NAME, version=PREP_COMPONENT_VERSION)
    train = ml_client.components.get(TRAIN_COMPONENT_NAME, version=TRAIN_COMPONENT_VERSION)


    # Get the official register_model component from registry
    register_model = registry_client.components.get(name="register_model", version="0.0.21")

    @pipeline(
        description="GOT pipeline: prepare -> train -> register model",
        default_compute=DEFAULT_COMPUTE,
    )
    def got_pipeline():
        raw = Input(type="mltable", path=f"azureml:{RAW_DATA_ASSET}")

        prep_job = prep(
            input_folder=raw,
            target_col="house_affiliation",
            test_size=0.2,
            seed=42,
            stratify=1,
        )

        train_job = train(
            train_ready=prep_job.outputs.out_train,
            test_ready=prep_job.outputs.out_test,
            target_col="house_affiliation",
            max_depth=5,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42,
        )

        # register_model expects MLflow model folder with MLmodel at root.
        # training.py now saves MLflow model to model_output root => OK.
        reg_job = register_model(
            model_path=train_job.outputs.model_output,
            model_name=MODEL_NAME,
            model_description="Decision Tree model for GOT house affiliation",
            model_type="mlflow_model",
        )

        return {
            "train_data": prep_job.outputs.out_train,
            "test_data": prep_job.outputs.out_test,
            "model_folder": train_job.outputs.model_output,
            "registration_details": reg_job.outputs.registration_details_folder,
        }

    job = got_pipeline()
    job.display_name = f"got-pipeline-{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"

    created = ml_client.jobs.create_or_update(job)
    print("✅ Submitted pipeline job:", created.name)
    print("Check Azure ML Studio → Jobs / Pipelines")


if __name__ == "__main__":
    main()
