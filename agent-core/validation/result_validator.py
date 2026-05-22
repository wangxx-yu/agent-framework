"""结果校验器 —— 根据 output_schema 验证工具/Skill 输出"""

## 文件职责：结果校验器：基于 JSON Schema 的工具输出验证
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ValidationResult:
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    validated_data: dict[str, Any] = field(default_factory=dict)


class ResultValidator:
    """根据 JSON Schema 校验输出数据"""

    @classmethod
    def validate(cls, data: Any, schema: dict[str, Any]) -> ValidationResult:
        result = ValidationResult(valid=True, validated_data={})
        if not schema:
            result.validated_data = data if isinstance(data, dict) else {"value": data}
            return result
        if not isinstance(data, dict):
            result.errors.append(f"期望 dict，实际 {type(data).__name__}")
            result.valid = False
            return result
        for field_name, field_schema in schema.items():
            expected_type = field_schema.get("type", "any")
            if field_name not in data:
                result.errors.append(f"缺少必填字段: {field_name}")
                result.valid = False
                continue
            actual = data.get(field_name)
            type_check = cls._check_type(actual, expected_type)
            if not type_check.valid:
                result.errors.append(f"字段 {field_name}: {type_check.errors[0]}")
                result.valid = False
            else:
                result.validated_data[field_name] = actual
        return result

    @classmethod
    def _check_type(cls, value: Any, expected: str) -> ValidationResult:
        type_map = {
            "string": str, "str": str,
            "integer": int, "int": int,
            "number": (int, float),
            "float": float,
            "boolean": bool, "bool": bool,
            "array": list, "list": list,
            "object": dict, "dict": dict,
        }
        if expected == "any":
            return ValidationResult(valid=True)
        expected_types = type_map.get(expected)
        if expected_types is None:
            return ValidationResult(valid=True)
        if isinstance(expected_types, tuple):
            ok = isinstance(value, expected_types)
        else:
            ok = isinstance(value, expected_types)
        if ok:
            return ValidationResult(valid=True)
        return ValidationResult(valid=False, errors=[f"期望 {expected}，实际 {type(value).__name__}"])

    @classmethod
    def validate_skill_output(cls, skill_name: str, data: dict, output_schema: dict) -> ValidationResult:
        result = cls.validate(data, output_schema)
        if not result.valid:
            result.errors.insert(0, f"[Skill: {skill_name}]")
        return result


validate = ResultValidator.validate
