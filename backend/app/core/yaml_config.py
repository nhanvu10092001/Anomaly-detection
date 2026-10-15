import os
import typing
import yaml


def load_yaml_settings(model_cls, default_path: str, path_env: str):
    """Nạp cấu hình từ file YAML và cho phép ghi đè qua biến môi trường trùng tên viết hoa."""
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
