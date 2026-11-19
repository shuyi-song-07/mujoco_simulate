"""Explicit DINOv3 experiment configuration and reproducible local resources."""
from dataclasses import asdict, dataclass
import hashlib
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "vit_small_patch16_dinov3.lvd1689m"
TIMM_VERSION = "1.0.22"
EXPERIMENT = "dinov3_vits16_frozen"


@dataclass(frozen=True)
class VisionConfig:
    backbone: str = "dinov3"
    model_name: str = MODEL
    frozen: bool = True
    padding: str = "replicate_right_bottom_to_patch16"
    normalization: str = "imagenet_rgb_mean_std"
    timm_version: str = TIMM_VERSION

    def __post_init__(self):
        if (self.backbone != "dinov3" or self.model_name != MODEL
                or self.padding != "replicate_right_bottom_to_patch16"
                or self.normalization != "imagenet_rgb_mean_std"
                or self.timm_version != TIMM_VERSION or self.frozen is not True):
            raise ValueError("This experiment supports only the pinned frozen DINOv3 ViT-S/16 profile")


def validate_vision(value, variant="baseline"):
    if value is None:
        return  # Missing field is the historical ResNet18 graph.
    if not isinstance(value, dict):
        raise ValueError("model.vision must be an object or null")
    VisionConfig(**value)
    if variant != "baseline":
        raise ValueError("DINOv3 first-stage experiment does not enable auxiliary losses")


def validate_experiment(config):
    vision = config["model"].get("vision")
    validate_vision(vision, config.get("variant", config["model"].get("variant", "baseline")))
    if vision is not None and config.get("experiment_id") != EXPERIMENT:
        raise ValueError(f"DINOv3 runs must explicitly use experiment_id={EXPERIMENT}")
    if config.get("experiment_id") == EXPERIMENT and vision is None:
        raise ValueError("DINOv3 experiment requires model.vision")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_paths(algorithm):
    return [*sorted((ROOT / "training/vision").glob("*.py")),
            ROOT / "training" / algorithm / "vision.py"]


def provenance(vision, weights, algorithm):
    selected = VisionConfig(**vision)
    actual = version("timm")
    if actual != selected.timm_version:
        raise ValueError(f"DINOv3 requires timm=={selected.timm_version}; found {actual}")
    if weights is None or not Path(weights).is_file():
        raise FileNotFoundError("New DINOv3 training requires local pretrained backbone_weights")
    return {"config": asdict(selected), "pretrained_weights_sha256": sha256(weights),
            "packages": {name: version(name) for name in ("timm", "safetensors")},
            "source_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_paths(algorithm)}}


def verify_provenance(record, vision, algorithm):
    if record.get("config") != asdict(VisionConfig(**vision)):
        raise ValueError("Frozen vision configuration differs")
    expected = {p.relative_to(ROOT).as_posix(): sha256(p) for p in source_paths(algorithm)}
    if record.get("source_sha256") != expected:
        raise ValueError("Frozen vision source changed")
    if record.get("packages") != {name: version(name) for name in ("timm", "safetensors")}:
        raise ValueError("Frozen vision dependency versions changed")
