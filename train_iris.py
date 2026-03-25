import csv
import json
import random
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim


CLASS_NAMES = [
    "Iris-setosa",
    "Iris-versicolor",
    "Iris-virginica",
]
SPECIES_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
REQUIRED_COLUMNS = {
    "Id",
    "SepalLengthCm",
    "SepalWidthCm",
    "PetalLengthCm",
    "PetalWidthCm",
    "Species",
}


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            "config.json was not found. Create it in the project folder."
        )

    with config_path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    required_keys = {
        "seed",
        "train_ratio",
        "learning_rate",
        "epochs",
        "hidden_size",
        "use_dropout",
        "dropout_probability",
        "use_early_stopping",
        "early_stopping_patience",
        "use_weight_decay",
        "weight_decay",
        "print_every",
    }
    missing_keys = sorted(required_keys - set(config.keys()))
    if missing_keys:
        raise ValueError(
            f"config.json is missing keys: {', '.join(missing_keys)}"
        )

    if not 0.0 < float(config["train_ratio"]) < 1.0:
        raise ValueError("train_ratio must be between 0 and 1.")
    if int(config["epochs"]) <= 0:
        raise ValueError("epochs must be greater than 0.")
    if int(config["hidden_size"]) <= 0:
        raise ValueError("hidden_size must be greater than 0.")
    if float(config["learning_rate"]) <= 0:
        raise ValueError("learning_rate must be greater than 0.")
    if int(config["print_every"]) <= 0:
        raise ValueError("print_every must be greater than 0.")
    if not 0.0 <= float(config["dropout_probability"]) < 1.0:
        raise ValueError("dropout_probability must be in the range [0, 1).")
    if float(config["weight_decay"]) < 0:
        raise ValueError("weight_decay cannot be negative.")
    if int(config["early_stopping_patience"]) <= 0:
        raise ValueError("early_stopping_patience must be greater than 0.")

    return config


def load_iris_csv(csv_path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    if not csv_path.exists():
        raise FileNotFoundError(
            "Iris.csv was not found. Place a local CSV named 'Iris.csv' in the "
            "project folder with columns: Id, SepalLengthCm, SepalWidthCm, "
            "PetalLengthCm, PetalWidthCm, Species."
        )

    features: list[list[float]] = []
    labels: list[int] = []

    with csv_path.open("r", newline="") as handle:
        reader = csv.DictReader(handle)
        field_names = set(reader.fieldnames or [])
        missing_columns = sorted(REQUIRED_COLUMNS - field_names)
        if missing_columns:
            raise ValueError(
                f"Iris.csv is missing columns: {', '.join(missing_columns)}"
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                feature_row = [
                    float(row["SepalLengthCm"]),
                    float(row["SepalWidthCm"]),
                    float(row["PetalLengthCm"]),
                    float(row["PetalWidthCm"]),
                ]
            except ValueError as error:
                raise ValueError(
                    f"Invalid numeric value in Iris.csv at row {row_number}."
                ) from error

            species = row["Species"].strip()
            if species not in SPECIES_TO_INDEX:
                allowed_values = ", ".join(CLASS_NAMES)
                raise ValueError(
                    f"Unknown species '{species}' at row {row_number}. "
                    f"Allowed values: {allowed_values}."
                )

            features.append(feature_row)
            labels.append(SPECIES_TO_INDEX[species])

    X = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.long)
    return X, y


def train_test_split(
    X: torch.Tensor,
    y: torch.Tensor,
    train_ratio: float,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    indices = list(range(len(X)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    split_index = int(len(indices) * train_ratio)
    train_indices = torch.tensor(indices[:split_index], dtype=torch.long)
    test_indices = torch.tensor(indices[split_index:], dtype=torch.long)

    train_X = X[train_indices]
    test_X = X[test_indices]
    train_y = y[train_indices]
    test_y = y[test_indices]
    return train_X, test_X, train_y, test_y


def standardize_features(
    train_X: torch.Tensor,
    test_X: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mean = train_X.mean(dim=0, keepdim=True)
    std = train_X.std(dim=0, unbiased=False, keepdim=True)
    std = torch.where(std == 0, torch.ones_like(std), std)

    train_X_standardized = (train_X - mean) / std
    test_X_standardized = (test_X - mean) / std
    return train_X_standardized, test_X_standardized, mean, std


class IrisExperimentNet(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        use_dropout: bool,
        dropout_probability: float,
    ) -> None:
        super().__init__()
        self.hidden = nn.Linear(in_features=4, out_features=hidden_size)
        self.relu = nn.ReLU()
        self.dropout = (
            nn.Dropout(p=dropout_probability)
            if use_dropout
            else nn.Identity()
        )
        self.output = nn.Linear(in_features=hidden_size, out_features=3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.hidden(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.output(x)
        return x


def evaluate_model(
    model: IrisExperimentNet,
    X: torch.Tensor,
    y: torch.Tensor,
    criterion: nn.Module,
) -> dict[str, float | torch.Tensor]:
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = float(criterion(logits, y).item())
        predictions = torch.argmax(logits, dim=1)
        accuracy = float((predictions == y).float().mean().item())

    return {
        "loss": loss,
        "accuracy": accuracy,
        "predictions": predictions,
        "logits": logits,
    }


def clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().clone()
        for name, parameter in model.state_dict().items()
    }


def print_config_summary(config: dict[str, Any]) -> None:
    print("\nExperiment configuration:")
    print(f"- seed: {config['seed']}")
    print(f"- train_ratio: {config['train_ratio']}")
    print(f"- learning_rate: {config['learning_rate']}")
    print(f"- epochs: {config['epochs']}")
    print(f"- hidden_size: {config['hidden_size']}")
    print(f"- use_dropout: {config['use_dropout']}")
    print(f"- dropout_probability: {config['dropout_probability']}")
    print(f"- use_early_stopping: {config['use_early_stopping']}")
    print(f"- early_stopping_patience: {config['early_stopping_patience']}")
    print(f"- use_weight_decay: {config['use_weight_decay']}")
    print(f"- weight_decay: {config['weight_decay']}")
    print(f"- print_every: {config['print_every']}")


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    config_path = project_dir / "config.json"
    csv_path = project_dir / "Iris.csv"

    config = load_config(config_path)

    seed = int(config["seed"])
    random.seed(seed)
    torch.manual_seed(seed)

    print_config_summary(config)

    X, y = load_iris_csv(csv_path)
    print(f"\nLoaded dataset from: {csv_path.name}")
    print(f"- X shape: {tuple(X.shape)}")
    print(f"- y shape: {tuple(y.shape)}")

    raw_train_X, raw_test_X, train_y, test_y = train_test_split(
        X,
        y,
        train_ratio=float(config["train_ratio"]),
        seed=seed,
    )
    print(f"- train set shape: {tuple(raw_train_X.shape)}")
    print(f"- test set shape: {tuple(raw_test_X.shape)}")

    train_X, test_X, train_mean, train_std = standardize_features(
        raw_train_X,
        raw_test_X,
    )
    print("\nStandardization values taken from the training set:")
    print(f"- mean: {train_mean.squeeze(0).tolist()}")
    print(f"- std: {train_std.squeeze(0).tolist()}")

    model = IrisExperimentNet(
        hidden_size=int(config["hidden_size"]),
        use_dropout=bool(config["use_dropout"]),
        dropout_probability=float(config["dropout_probability"]),
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=(
            float(config["weight_decay"])
            if bool(config["use_weight_decay"])
            else 0.0
        ),
    )

    print("\nModel summary:")
    print("- input layer: 4 features")
    print(f"- hidden layer: {config['hidden_size']} neurons + ReLU")
    print(
        f"- dropout: {'on' if config['use_dropout'] else 'off'}"
        f" (p={config['dropout_probability']})"
    )
    print("- output layer: 3 logits")
    print("- loss: CrossEntropyLoss")
    print(
        "- optimizer: Adam"
        + (
            f" with weight_decay={config['weight_decay']}"
            if config["use_weight_decay"]
            else " without weight decay"
        )
    )

    epochs = int(config["epochs"])
    print_every = int(config["print_every"])
    use_early_stopping = bool(config["use_early_stopping"])
    patience = int(config["early_stopping_patience"])

    best_test_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0
    best_state: dict[str, torch.Tensor] | None = None

    for epoch in range(1, epochs + 1):
        model.train()
        logits = model(train_X)
        loss = criterion(logits, train_y)

        if epoch == 1:
            print("\nTensor shapes at the first training step:")
            print(f"- train_X: {tuple(train_X.shape)}")
            print(f"- logits: {tuple(logits.shape)}")
            print(f"- train_y: {tuple(train_y.shape)}")

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_metrics = evaluate_model(model, train_X, train_y, criterion)
        test_metrics = evaluate_model(model, test_X, test_y, criterion)

        if test_metrics["loss"] < best_test_loss:
            best_test_loss = float(test_metrics["loss"])
            best_epoch = epoch
            best_state = clone_state_dict(model)
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch == 1 or epoch % print_every == 0 or epoch == epochs:
            print(
                f"Epoch {epoch:06d} | "
                f"train_loss={train_metrics['loss']:.4f} | "
                f"train_acc={train_metrics['accuracy']:.4f} | "
                f"test_loss={test_metrics['loss']:.4f} | "
                f"test_acc={test_metrics['accuracy']:.4f}"
            )
            if use_early_stopping:
                print(
                    f"  Early stopping monitor: "
                    f"best_test_loss={best_test_loss:.4f} at epoch {best_epoch}, "
                    f"epochs_without_improvement={epochs_without_improvement}"
                )

        if use_early_stopping and epochs_without_improvement >= patience:
            print(
                f"\nEarly stopping triggered at epoch {epoch}. "
                f"Best test loss was {best_test_loss:.4f} at epoch {best_epoch}."
            )
            break

    if use_early_stopping and best_state is not None:
        model.load_state_dict(best_state)
        print(f"Restored model weights from epoch {best_epoch}.")

    final_train_metrics = evaluate_model(model, train_X, train_y, criterion)
    final_test_metrics = evaluate_model(model, test_X, test_y, criterion)

    print("\nFinal results:")
    print(
        f"Train -> loss={final_train_metrics['loss']:.4f}, "
        f"accuracy={final_train_metrics['accuracy']:.4f}"
    )
    print(
        f"Test  -> loss={final_test_metrics['loss']:.4f}, "
        f"accuracy={final_test_metrics['accuracy']:.4f}"
    )

    print("\nSample predictions on test set:")
    test_probabilities = torch.softmax(final_test_metrics["logits"], dim=1)
    sample_count = min(5, len(test_X))
    for index in range(sample_count):
        raw_features = raw_test_X[index].tolist()
        predicted_index = int(final_test_metrics["predictions"][index].item())
        real_index = int(test_y[index].item())
        confidence = float(test_probabilities[index, predicted_index].item())
        print(
            f"Example {index + 1}: "
            f"features={raw_features} | "
            f"predicted={CLASS_NAMES[predicted_index]} | "
            f"real={CLASS_NAMES[real_index]} | "
            f"confidence={confidence:.4f}"
        )

    if not use_early_stopping:
        print(
            "\nEarly stopping was disabled for this run, so the model kept training "
            "until the configured epoch limit."
        )


if __name__ == "__main__":
    main()
