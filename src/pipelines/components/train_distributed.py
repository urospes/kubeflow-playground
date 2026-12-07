from typing import List
from kfp import dsl


@dsl.component(
    base_image="pytorch/pytorch:2.8.0-cuda12.9-cudnn9-runtime",
    packages_to_install=["kubeflow==0.2.1", "kubeflow-trainer-api==2.1.0"],
)
def train(
    metadata: dict,
    train_dataset: dsl.Input[dsl.Dataset],
    test_dataset: dsl.Input[dsl.Dataset],
    layer_config: List[int],
    learning_rate: float = 1e-3,
    n_epochs: int = 1,
):
    from kubeflow.trainer import (
        TrainerClient,
        CustomTrainer,
        Initializer,
        S3DatasetInitializer,
    )
    from kubeflow.trainer.options import Name
    from kubeflow.trainer.constants import constants

    def train_wrapper_func(
        layer_config: list[int], learning_rate: float, n_epochs: int, metadata: dict
    ):
        import pandas as pd
        import torch
        import onnx
        from model_registry import ModelRegistry
        from model_registry.utils import S3Params
        from typing import List, Optional
        import os

        class PandasDataset(torch.utils.data.Dataset):
            def __init__(self, csv_path: str, target_col: str):
                dataframe = pd.read_csv(csv_path)
                self.features = dataframe.drop(target_col, axis=1)
                self.labels = dataframe[target_col]

            def __len__(self):
                return self.features.shape[0]

            def __getitem__(self, idx: int):
                return (
                    torch.tensor(self.features.iloc[idx], dtype=torch.float32),
                    torch.tensor(self.labels.iloc[idx], dtype=torch.float32).view(1),
                )

        class NNRegresor(torch.nn.Module):
            def __init__(self, layer_config: List[int]):
                super().__init__()
                self.layers = torch.nn.Sequential()
                for i in range(len(layer_config) - 1):
                    self.layers.append(
                        torch.nn.Linear(layer_config[i], layer_config[i + 1])
                    )
                    if i < len(layer_config) - 2:
                        self.layers.append(torch.nn.ReLU())

            def forward(self, x):
                return self.layers(x)

        def train_model(
            model: NNRegresor,
            dataloader: torch.utils.data.DataLoader,
            optimizer: torch.optim.Optimizer,
            loss_fn: torch.nn.Module,
            device: str,
        ):
            model.train()

            train_size = len(dataloader.dataset)
            for batch, (x_train, y_train) in enumerate(dataloader):
                x_train = x_train.to(device)
                y_train = y_train.to(device)

                y_pred = model(x_train)
                loss = loss_fn(y_pred, y_train)

                loss.backward()
                optimizer.step()
                optimizer.zero_grad()

                if batch % 10 == 0:
                    loss, current = loss.item(), (batch + 1) * len(x_train)
                    print(f"loss: {loss:>7f}  [{current:>5d}/{train_size:>5d}]")

        def evaluate_model(
            model: NNRegresor,
            dataloader: torch.utils.data.DataLoader,
            loss_fn: torch.nn.Module,
            device: str,
        ):
            model.eval()
            test_loss, n_correct = 0, 0
            with torch.no_grad():
                for x_test, y_test in dataloader:
                    x_test = x_test.to(device)
                    y_test = y_test.to(device)
                    y_pred = model(x_test)
                    test_loss += loss_fn(y_pred, y_test).item()
                    n_correct += (
                        (y_pred.argmax(1) == y_test).type(torch.float).sum().item()
                    )

            print(f"Avg. loss: {test_loss / len(dataloader):>8f} \n")

        def train_loop(
            model: NNRegresor,
            train_dataloader: torch.utils.data.DataLoader,
            test_dataloader: torch.utils.data.DataLoader,
            loss_fn: torch.nn.Module,
            optimizer: torch.optim.Optimizer,
            n_epochs: int,
            device: str,
        ):
            for i in range(n_epochs):
                print(f"Epoch {i + 1}\n------------------------------------------")
                train_model(
                    model=model,
                    dataloader=train_dataloader,
                    loss_fn=loss_fn,
                    optimizer=optimizer,
                    device=device,
                )
                evaluate_model(
                    model=model,
                    dataloader=test_dataloader,
                    loss_fn=loss_fn,
                    device=device,
                )

        def save_model(registry: Optional[ModelRegistry] = None):
            model_dir = os.path.join("tmp", metadata["model_name"], "1")
            os.makedirs(model_dir, exist_ok=True)
            onnx_path = os.path.join(model_dir, "model.onnx")
            dummy_input = torch.randn(1, 8, device=device)
            torch.onnx.export(
                model,
                dummy_input,
                onnx_path,
                input_names=["features"],
                output_names=["fuel_consumption"],
                dynamic_axes={
                    "features": {0: "batch_size"},
                    "fuel_consumption": {0: "batch_size"},
                },
                opset_version=17,
            )
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            print("ONNX model is valid!")
            print(onnx.helper.printable_graph(onnx_model.graph))

            if registry:
                registry.upload_artifact_and_register_model(
                    name=metadata["model_name"],
                    model_files_path="tmp/",
                    author="uros pesic",
                    version=metadata["model_version"],
                    model_format_name="onnx",
                    model_format_version="17",
                    upload_params=S3Params(
                        bucket_name="models",
                        s3_prefix=f"{metadata['model_name']}/nn-model",
                        access_key_id="minioadmin",
                        secret_access_key="minioadmin",
                        endpoint_url="http://silo-access-service.silo.svc.cluster.local:9000",
                    ),
                )

        # --- MAIN ---
        device, backend = (
            ("cuda", "nccl") if torch.cuda.is_available() else ("cpu", "gloo")
        )
        torch.distributed.init_process_group(backend=backend)
        print(
            "Distributed Training with WORLD_SIZE: {}, RANK: {}, LOCAL_RANK: {}.".format(
                torch.distributed.get_world_size(),
                torch.distributed.get_rank(),
                int(os.getenv("LOCAL_RANK", 0)),
            )
        )

        train_data = PandasDataset(
            csv_path="/workspace/dataset/train_dataset", target_col="vehicle_fuel"
        )
        print("TRAINING DATASET SIZE:", len(train_data))
        train_dataloader = torch.utils.data.DataLoader(
            train_data,
            batch_size=32,
            sampler=torch.utils.data.DistributedSampler(train_data, shuffle=True),
        )
        test_data = PandasDataset(
            csv_path="/workspace/dataset/test_dataset", target_col="vehicle_fuel"
        )
        print("TEST DATASET SIZE:", len(test_data))
        test_dataloader = torch.utils.data.DataLoader(
            test_data,
            batch_size=32,
            sampler=torch.utils.data.DistributedSampler(test_data, shuffle=False),
        )

        model = torch.nn.parallel.DistributedDataParallel(
            NNRegresor(layer_config=tuple(layer_config)).to(device)
        )
        loss_fn = torch.nn.MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

        train_loop(
            model=model,
            train_dataloader=train_dataloader,
            test_dataloader=test_dataloader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            n_epochs=n_epochs,
            device=device,
        )

        torch.distributed.barrier()
        if torch.distributed.get_rank() == 0:
            save_model(
                registry=ModelRegistry(
                    server_address="http://model-registry-service.kubeflow-user-example-com.svc.cluster.local",
                    port=8080,
                    author="uros pesic",
                    is_secure=False,
                ),
            )
            print("Training is finished")
        torch.distributed.destroy_process_group()

    dataset_paths = f"s3://{'/'.join(train_dataset.path.split('/')[2:-1])}/"
    train_job = TrainerClient().train(
        runtime=TrainerClient().get_runtime("torch-distributed-no-istio"),
        initializer=Initializer(
            dataset=S3DatasetInitializer(
                storage_uri=dataset_paths,
                endpoint="http://minio-service.kubeflow.svc.cluster.local:9000",
                access_key_id="minio",
                secret_access_key="minio123",
            )
        ),
        trainer=CustomTrainer(
            func=train_wrapper_func,
            func_args={
                "layer_config": layer_config,
                "learning_rate": learning_rate,
                "n_epochs": n_epochs,
                "metadata": metadata,
            },
            num_nodes=1,
            resources_per_node={
                "cpu": 1,
                "memory": "2Gi",
            },
            packages_to_install=[
                "pandas==2.3.3",
                "onnx",
                "model-registry[s3]==0.3.8",
                "boto3",
            ],
        ),
        options=[Name(name=metadata["job_name"])],
    )
    TrainerClient().wait_for_job_status(
        name=train_job,
        status={constants.TRAINJOB_COMPLETE},
        polling_interval=10,
        timeout=300,
    )
