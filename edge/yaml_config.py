import os
import typing

import yaml


def load_yaml_settings(model_cls, default_path: str, path_env: str):
    """Nạp config từ file YAML (đường dẫn có thể đổi qua biến môi trường path_env).
    Biến môi trường trùng tên field (UPPER_CASE) ghi đè giá trị trong YAML — dùng cho khác biệt theo môi trường (Docker vs local)."""
    path = os.getenv(path_env, default_path)
    with open(path, "r", encoding="utf-8") as f:
        data = {k.upper(): v for k, v in (yaml.safe_load(f) or {}).items()}

    for name, field in model_cls.model_fields.items():
        if typing.get_origin(field.annotation) in (list, dict):
            continue
        env_val = os.getenv(name)
        if env_val is not None:
            data[name] = env_val
    return model_cls(**data)


def resolve_asset_path(path: str) -> str:
    """Tìm file tương đối so với cwd, /app (Docker) hoặc gốc repo."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../"))
    for base in ("/app", repo_root):
        candidate = os.path.join(base, path)
        if os.path.exists(candidate):
            return candidate
    return path
