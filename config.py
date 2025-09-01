
from dataclasses import dataclass, field
from typing import List, Optional, Dict

@dataclass
class OptimizerConfig:
    name: str = "adamw"
    lr: float = 3e-4
    weight_decay: float = 1e-5
    clipnorm: Optional[float] = 1.0

@dataclass
class LossConfig:
    name: str = "binary_crossentropy"
    from_logits: bool = False
    label_smoothing: float = 0.0
    ignore_index: Optional[float] = None

@dataclass
class ModelTypeConfig:
    num_labels: int = 1
    head_hidden: List[int] = field(default_factory=lambda: [128, 64])
    head_bn: bool = True
    head_dropout: float = 0.1
    block_type: str = "resnet"  # "mlp", "resnet", "mmoe"
    block_widths: List[int] = field(default_factory=lambda: [256, 256, 128])
    block_dropout: float = 0.1
    block_expansion: float = 2.0

@dataclass
class MMoEConfig:
    enabled: bool = False
    num_experts: int = 8
    expert_hidden: List[int] = field(default_factory=lambda: [128, 64])
    expert_dropout: float = 0.1
    expert_activation: str = "gelu"
    use_bn: bool = True
    task_names: List[str] = field(default_factory=list)
    task_head_hidden: List[int] = field(default_factory=lambda: [64])
    task_head_dropout: float = 0.1
    gate_activation: str = "softmax"

@dataclass
class FeatureConfig:
    cat_features: List[str] = field(default_factory=list)
    num_features: List[str] = field(default_factory=list)
    cat_vocab: Dict[str, List[str]] = field(default_factory=dict)
    embedding_dim: int = 16
    numerical_preproc: List[str] = field(default_factory=lambda: ["impute_zero","batch_norm"])
    # quantile (user impl)
    quantile_boundaries: Dict[str, List[float]] = field(default_factory=dict)
    quantile_references: Dict[str, List[float]] = field(default_factory=dict)
    quantile_output_distribution: str = "uniform"  # or "normal"
    quantile_group_key: str | None = None
    quantile_fit_params: dict = field(default_factory=dict)
    quantile_boundaries_group: dict = field(default_factory=dict)  # group -> {feat: [..]}
    quantile_references_group: dict = field(default_factory=dict)  # group -> {feat: [..]}
    # softbin (user impl)
    softbin_num_cut: int = 10
    softbin_temperature: float = 0.2
    softbin_output: str = "concat"  # "concat" or "replace"
    # (legacy - unused for user softbin)
    softbin_bins: Dict[str, List[float]] = field(default_factory=dict)
    # group-wise norm
    group_norm_key: str | None = None
    group_norm_means: Dict[str, Dict[str, float]] = field(default_factory=dict)
    group_norm_stds: Dict[str, Dict[str, float]] = field(default_factory=dict)
    group_norm_default_mean: float = 0.0
    group_norm_default_std: float = 1.0

@dataclass
class TrainConfig:
    optimizer: OptimizerConfig = OptimizerConfig()
    loss: LossConfig = LossConfig()
    model: ModelTypeConfig = ModelTypeConfig()
    mmoe: MMoEConfig = MMoEConfig()
    features: FeatureConfig = FeatureConfig()
    mixed_precision: bool = False
    seed: int = 42
