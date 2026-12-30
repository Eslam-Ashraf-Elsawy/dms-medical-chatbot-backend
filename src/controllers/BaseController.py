from pathlib import Path

from helpers.config import PROJECT_ROOT, get_settings


class BaseController:
    """Shared base controller exposing project settings and resolved data paths."""

    def __init__(self):
        self.app_settings = get_settings()
        self.project_root: Path = PROJECT_ROOT
        self.data_dir: Path = PROJECT_ROOT / "data"
