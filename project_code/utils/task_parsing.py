# python >= 3.11
from typing import List, Literal, Optional

import tomli as tomllib
from pydantic import BaseModel, ConfigDict, model_validator


def load_toml(path: str) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


class _TemplateModel(BaseModel):
    """Shared configuration for TOML-backed models."""

    model_config = ConfigDict(extra="ignore")


class NetworkSpec(_TemplateModel):
    weight_path: str
    descriptor: str


class GeneralInfo(_TemplateModel):
    task_type: Literal["type1", "type2", "type3", "type4"]
    verified: Optional[bool] = None
    time: Optional[float] = None


class Task1GeneralInfo(GeneralInfo):
    task_type: Literal["type1"]
    formula: str


class Task2GeneralInfo(GeneralInfo):
    task_type: Literal["type2"]


class Task3GeneralInfo(GeneralInfo):
    task_type: Literal["type3"]
    formula: str
    target_label: Optional[int] = None


class Task4GeneralInfo(GeneralInfo):
    task_type: Literal["type4"]
    formula: str
    base_accuracy_clean: float
    target_accuracy_clean: float
    base_accuracy_adv: float
    target_accuracy_adv: float


class Task1Input(_TemplateModel):
    total_num_features: int
    continuous_features: List[int]
    categorical_features: List[List[int]]
    input: List[float]
    target: List[float]

    @model_validator(mode="after")
    def check_dimensions(self):
        input_len = len(self.input)
        if input_len != self.total_num_features:
            raise ValueError(
                "Length of Task1 input vector must match total_num_features "
                f"({input_len} != {self.total_num_features})"
            )
        for idx in self.continuous_features:
            if not (0 <= idx < self.total_num_features):
                raise ValueError("continuous_features indices must be within input dimensions")
        for group in self.categorical_features:
            for idx in group:
                if not (0 <= idx < self.total_num_features):
                    raise ValueError(
                        "categorical_features indices must be within input dimensions"
                    )
        return self


class Task2Input(_TemplateModel):
    latent_dim: int
    box_lower: List[float]
    box_upper: List[float]

    @model_validator(mode="after")
    def check_box_shapes(self):
        lower_len = len(self.box_lower)
        upper_len = len(self.box_upper)
        if lower_len != upper_len:
            raise ValueError("box_lower and box_upper must have the same length")
        if lower_len != self.latent_dim:
            raise ValueError(
                f"Latent dimension ({self.latent_dim}) must match box bounds ({lower_len})"
            )
        return self


class Task3Input(_TemplateModel):
    input: List[float]
    total_num_features: int
    continuous_features: List[int]
    categorical_features: List[List[int]]

    @model_validator(mode="after")
    def check_shape(self):
        if len(self.input) != self.total_num_features:
            raise ValueError(
                "Length of Task3 input vector must match total_num_features "
                f"({len(self.input)} != {self.total_num_features})"
            )
        return self


class Task4Input(_TemplateModel):
    total_num_features: int
    continuous_features: List[int]
    categorical_features: List[List[int]]
    encoder_descriptor: str
    dataset_path: str

    @model_validator(mode="after")
    def check_dimensions(self):
        for idx in self.continuous_features:
            if not (0 <= idx < self.total_num_features):
                raise ValueError("continuous_features indices must be within input dimensions")
        for group in self.categorical_features:
            for idx in group:
                if not (0 <= idx < self.total_num_features):
                    raise ValueError(
                        "categorical_features indices must be within input dimensions"
                    )
        return self


class Task1(_TemplateModel):
    general_info: Task1GeneralInfo
    network: NetworkSpec
    input: Task1Input


class Task2(_TemplateModel):
    general_info: Task2GeneralInfo
    network: NetworkSpec
    input: Task2Input


class Task3(_TemplateModel):
    general_info: Task3GeneralInfo
    encoder: NetworkSpec
    classifier: NetworkSpec
    input: Task3Input


class Task4(_TemplateModel):
    general_info: Task4GeneralInfo
    classifier: NetworkSpec
    input: Task4Input


# Union dispatcher
Task = Task1 | Task2 | Task3 | Task4


def parse_testcase(path: str) -> Task:
    data = load_toml(path)
    general_info = data.get("general_info")
    if not isinstance(general_info, dict):
        raise ValueError("TOML specification must contain a [general_info] section")

    task_type = general_info.get("task_type")
    if task_type == "type1":
        return Task1(**data)
    if task_type == "type2":
        return Task2(**data)
    if task_type == "type3":
        return Task3(**data)
    if task_type == "type4":
        return Task4(**data)

    raise ValueError(f"Unknown task_type: {task_type!r}")
