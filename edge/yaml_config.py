import os
import typing
import yaml

EDGE_DIR = os.path.dirname(os.path.abspath(__file__))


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


def resolve_asset_path(path: str) -> str:
    """Tìm file tài nguyên tương đối so với thư mục edge/."""
    if os.path.isabs(path) or os.path.exists(path):
        return path
    # Hỗ trợ cả đường dẫn 'assets/...' lẫn 'edge/assets/...'
    clean_rel = path.removeprefix("edge/")
    for base in (EDGE_DIR, "/app/edge", "/app"):
        candidate = os.path.join(base, clean_rel)
        if os.path.exists(candidate):
            return candidate
    return os.path.join(EDGE_DIR, clean_rel)
