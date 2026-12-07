from typing import Dict
from kfp import dsl


@dsl.component(
    base_image="python:3.12-slim",
    packages_to_install=["kserve==0.17.0", "scikit-learn==1.8.0", "model-registry==0.3.8"],
)
def serve_model(metadata: Dict, preprocessor: dsl.Input[dsl.Artifact]):
    from datetime import datetime
    from kubernetes import client
    from kserve import (
        constants,
        KServeClient,
        V1beta1InferenceService,
        V1beta1InferenceServiceSpec,
        V1beta1PredictorSpec,
        V1beta1TransformerSpec,
        V1beta1TritonSpec,
    )
    from model_registry import ModelRegistry

    namespace = "kubeflow-user-example-com"
    predictor_service_name = f"{metadata['model_name']}-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}-predictor"

    if preprocessor.path.startswith("/minio/"):
        preprocessor_path = "s3://" + preprocessor.path[len("/minio/") :]

    transformer_spec = V1beta1TransformerSpec(
        min_replicas=1,
        containers=[
            client.V1Container(
                name="inference-preprocessor",
                image="urospes/inference-preprocessor-custom:1.1",
                args=[
                    "--model_name",
                    metadata["model_name"],
                    "--transformer_uri",
                    preprocessor_path,
                ],
                env=[
                    client.V1EnvVar(
                        name="AWS_ACCESS_KEY_ID",
                        value_from=client.V1EnvVarSource(
                            secret_key_ref=client.V1SecretKeySelector(
                                name="minio-kserve-secret",
                                key="AWS_ACCESS_KEY_ID",
                            )
                        ),
                    ),
                    client.V1EnvVar(
                        name="AWS_SECRET_ACCESS_KEY",
                        value_from=client.V1EnvVarSource(
                            secret_key_ref=client.V1SecretKeySelector(
                                name="minio-kserve-secret",
                                key="AWS_SECRET_ACCESS_KEY",
                            )
                        ),
                    ),
                    client.V1EnvVar(
                        name="AWS_ENDPOINT_URL",
                        value="http://minio-service.kubeflow.svc.cluster.local:9000",
                    ),
                    client.V1EnvVar(
                        name="S3_USE_HTTPS",
                        value="0",
                    ),
                    client.V1EnvVar(
                        name="S3_VERIFY_SSL",
                        value="0",
                    ),
                ],
            )
        ],
    )

    registry = ModelRegistry(
        server_address="http://model-registry-service.kubeflow-user-example-com.svc.cluster.local",
        port=8080,
        author="uros pesic",
        is_secure=False,
    )
    model = registry.get_model_artifact(
        name=metadata["model_name"], version=metadata["model_version"]
    )
    predictor = V1beta1PredictorSpec(
        min_replicas=1,
        onnx=V1beta1TritonSpec(
            storage_uri=model.uri,
        ),
        service_account_name="kserve-silo-sa",
    )

    isvc = V1beta1InferenceService(
        api_version=constants.KSERVE_V1BETA1,
        kind="InferenceService",
        metadata=client.V1ObjectMeta(
            name=predictor_service_name,
            namespace=namespace,
            annotations={"sidecar.istio.io/inject": "false"},
        ),
        spec=V1beta1InferenceServiceSpec(
            predictor=predictor, transformer=transformer_spec
        ),
    )

    kserve_client = KServeClient()
    custom_api = kserve_client.api_instance

    # kubernetes>=35 models are pydantic and `body` must be a plain dict. Its
    # sanitize_for_serialization() falls back to to_dict() for the (old-style)
    # KServe models, which yields snake_case keys (api_version, ...) that the API
    # server rejects. Serialize KServe models via attribute_map (camelCase) and
    # hand nested kubernetes models to the client's serializer.
    def to_k8s_dict(obj):
        if isinstance(obj, list):
            return [to_k8s_dict(o) for o in obj]
        if isinstance(obj, dict):
            return {k: to_k8s_dict(v) for k, v in obj.items()}
        if hasattr(obj, "openapi_types") and hasattr(obj, "attribute_map") and not hasattr(obj, "model_dump"):
            return {
                obj.attribute_map[attr]: to_k8s_dict(getattr(obj, attr))
                for attr in obj.openapi_types
                if getattr(obj, attr) is not None
            }
        return custom_api.api_client.sanitize_for_serialization(obj)

    custom_api.create_namespaced_custom_object(
        group=constants.KSERVE_GROUP,
        version=constants.KSERVE_V1BETA1_VERSION,
        namespace=namespace,
        plural=constants.KSERVE_PLURAL_INFERENCESERVICE,
        body=to_k8s_dict(isvc),
    )

    kserve_client.wait_isvc_ready(predictor_service_name, namespace=namespace)
