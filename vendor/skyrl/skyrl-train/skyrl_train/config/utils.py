from pathlib import Path
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf, open_dict

CONFIG_DIR = Path(__file__).parent  # skyrl-train/config
DEFAULT_CONFIG_NAME = "ppo_base_config.yaml"
DATASET_ROLLOUT_OVERRIDES = "environment.task_sessions.task_spec.by_dataset"
FAMILY_ROLLOUT_OVERRIDES = "environment.task_sessions.task_spec.by_family"


def generation_context_limit(config: DictConfig) -> int:
    """Return the sequence bound shared by generation and loss normalization."""
    configured = int(config.max_input_length) + int(config.sampling_params.max_generate_length)
    model_limit = OmegaConf.select(config, "engine_init_kwargs.max_model_len")
    return configured if model_limit is None else min(configured, int(model_limit))


def normalize_logging_backends(config: DictConfig) -> None:
    """Resolve a loaded logger choice to the native collection representation."""
    selected = config.trainer.logger
    with open_dict(config):
        config.trainer.logger = (selected,) if isinstance(selected, str) else tuple(selected)


def get_default_config():
    with initialize_config_dir(config_dir=str(CONFIG_DIR)):
        cfg = compose(config_name=DEFAULT_CONFIG_NAME)
    normalize_logging_backends(cfg)
    return cfg


def load_policy_model_config(cfg: DictConfig, *, local_files_only: bool) -> object:
    """Read the configured policy revision, including locally registered models."""
    # Keep Transformers out of planning processes that never read model metadata.
    from transformers import AutoConfig
    from skyrl_train.models import register_local_models

    register_local_models()
    model = cfg.trainer.policy.model
    return AutoConfig.from_pretrained(
        model.path, trust_remote_code=True, revision=model.get("revision"), local_files_only=local_files_only
    )


def model_expert_count(config: object) -> int | None:
    """Return a model's declared expert count, including its text configuration."""
    for candidate in (config, getattr(config, "text_config", None)):
        if candidate is not None:
            for name in ("num_experts", "num_local_experts", "n_routed_experts"):
                value = getattr(candidate, name, None)
                if isinstance(value, int) and value > 0:
                    return value
    return None


if __name__ == "__main__":
    cfg = get_default_config()
