from pathlib import Path
from typing import Any, Optional

import yaml

from src.core.config import get_settings


class RuleLoader:
    """
    Đọc và quản lý các file cấu hình Rule tách riêng trong config/rules/:
    - chung.yaml: Rule Cấu trúc & Trình bày (structure, consistency, page)
    - chinh_ta.yaml: Rule Cơ học mặt chữ (co_hoc)
    - review_prompts.yaml: Prompt & ngưỡng hậu kiểm LLM (DOC_SPELL_SYSTEM, DOC_REVIEW_SYSTEM)
    """

    def __init__(self, rules_dir: Optional[str | Path] = None):
        settings = get_settings()
        self.rules_dir = Path(rules_dir or settings.rules_dir)

    def _load_yaml(self, filename: str) -> dict[str, Any]:
        path = self.rules_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Không tìm thấy file cấu hình rule: {path}")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}

    def load_chung_rules(self) -> dict[str, Any]:
        return self._load_yaml("chung.yaml")

    def load_chinh_ta_rules(self) -> dict[str, Any]:
        return self._load_yaml("chinh_ta.yaml")

    def load_review_prompts(self) -> dict[str, Any]:
        return self._load_yaml("review_prompts.yaml")
