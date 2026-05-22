"""Three-layer evaluation metrics and A/B testing framework with auto-rollback."""

## 文件职责：评估指标与A/B实验框架：三层指标 + 变体对比 + 自动止损回滚
from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── Layer definitions ────────────────────────────────────


class MetricLayer(str, Enum):
    EXECUTION = "execution"   # 执行层：延迟、token、成功率
    QUALITY = "quality"       # 质量层：正确性、相关性、连贯性
    VALUE = "value"           # 价值层：任务完成、用户满意、成本效率


@dataclass
class EvalMetric:
    name: str
    layer: MetricLayer
    value: float
    threshold: float          # 合格线
    direction: str = "higher"  # "higher"=越大越好 / "lower"=越小越好

    @property
    def passed(self) -> bool:
        if self.direction == "higher":
            return self.value >= self.threshold
        if self.direction == "lower":
            return self.value <= self.threshold
        raise ValueError(f"Unknown direction: {self.direction} (expected 'higher' or 'lower')")


@dataclass
class EvalReport:
    """单次评估报告。"""
    run_id: str
    variant: str               # "control" or "experiment_xxx"
    metrics: list[EvalMetric]
    timestamp: float = field(default_factory=time.time)
    raw_output: Any = None

    @property
    def overall_score(self) -> float:
        if not self.metrics:
            return 0.0
        return sum(m.value for m in self.metrics) / len(self.metrics)

    @property
    def pass_rate(self) -> float:
        if not self.metrics:
            return 1.0
        return sum(1 for m in self.metrics if m.passed) / len(self.metrics)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "variant": self.variant,
            "timestamp": self.timestamp,
            "overall_score": self.overall_score,
            "pass_rate": self.pass_rate,
            "metrics": [
                {"name": m.name, "layer": m.layer.value, "value": m.value,
                 "threshold": m.threshold, "passed": m.passed}
                for m in self.metrics
            ],
        }


# ── A/B Test Framework ──────────────────────────────────


@dataclass
class ABConfig:
    """A/B 实验配置。"""
    experiment_id: str
    control_variant: str = "control"
    experiment_variant: str = "experiment"
    min_samples: int = 10
    significance_threshold: float = 0.05   # p-value 阈值
    auto_rollback: bool = True
    rollback_threshold: float = -0.05       # 实验组低于对照组 5% 则自动回滚
    max_duration_seconds: float = 3600


@dataclass
class ABResult:
    """A/B 实验结果。"""
    experiment_id: str
    control_reports: list[EvalReport] = field(default_factory=list)
    experiment_reports: list[EvalReport] = field(default_factory=list)
    winner: str | None = None          # "control" / "experiment" / None (undecided)
    rolled_back: bool = False
    reason: str = ""

    @property
    def control_score(self) -> float:
        if not self.control_reports:
            return 0.0
        return sum(r.overall_score for r in self.control_reports) / len(self.control_reports)

    @property
    def experiment_score(self) -> float:
        if not self.experiment_reports:
            return 0.0
        return sum(r.overall_score for r in self.experiment_reports) / len(self.experiment_reports)

    @property
    def lift(self) -> float:
        """实验组相对对照组的提升百分比。"""
        cs = self.control_score
        if cs == 0.0:
            return 0.0
        return (self.experiment_score - cs) / cs

    def to_dict(self) -> dict:
        return {
            "experiment_id": self.experiment_id,
            "control_samples": len(self.control_reports),
            "experiment_samples": len(self.experiment_reports),
            "control_score": self.control_score,
            "experiment_score": self.experiment_score,
            "lift": self.lift,
            "winner": self.winner,
            "rolled_back": self.rolled_back,
            "reason": self.reason,
        }


class ABTestRunner:
    """A/B 实验运行器：收集报告、判定胜者、自动回滚。

    用法:
        runner = ABTestRunner(config)
        for i in range(20):
            report = evaluate_somehow(...)
            runner.add_report(report)
        result = runner.finalize()
    """

    def __init__(self, config: ABConfig, *, on_rollback: callable | None = None):
        self.config = config
        self._on_rollback = on_rollback
        self._result = ABResult(experiment_id=config.experiment_id)

    def add_report(self, report: EvalReport):
        """添加一份评估报告。"""
        if report.variant == self.config.control_variant:
            self._result.control_reports.append(report)
        elif report.variant == self.config.experiment_variant:
            self._result.experiment_reports.append(report)

    def finalize(self) -> ABResult:
        """收集足够样本后，判定胜负并决定是否回滚。"""
        c_len = len(self._result.control_reports)
        e_len = len(self._result.experiment_reports)

        if c_len < self.config.min_samples or e_len < self.config.min_samples:
            self._result.winner = None
            self._result.reason = f"Insufficient samples (control={c_len}, experiment={e_len}, need {self.config.min_samples})"
            return self._result

        lift = self._result.lift
        if lift > 0:
            self._result.winner = self.config.experiment_variant
            self._result.reason = f"Experiment wins: lift={lift:.2%}"
        elif lift < self.config.rollback_threshold and self.config.auto_rollback:
            self._result.winner = self.config.control_variant
            self._result.rolled_back = True
            self._result.reason = f"Auto-rollback: experiment underperforms (lift={lift:.2%})"
            if self._on_rollback:
                self._on_rollback(self._result)
        else:
            self._result.winner = None
            self._result.reason = f"No clear winner (lift={lift:.2%})"

        return self._result


# ── Metric Helpers ──────────────────────────────────────


def make_execution_metrics(latency_ms: float, tokens: int, success: bool) -> list[EvalMetric]:
    """生成执行层指标。"""
    return [
        EvalMetric(name="latency_ms", layer=MetricLayer.EXECUTION,
                   value=1.0 / max(latency_ms / 1000, 0.001), threshold=0.5, direction="higher"),
        EvalMetric(name="token_efficiency", layer=MetricLayer.EXECUTION,
                   value=min(1.0, 1000.0 / max(tokens, 1)), threshold=0.7, direction="higher"),
        EvalMetric(name="success", layer=MetricLayer.EXECUTION,
                   value=1.0 if success else 0.0, threshold=0.9, direction="higher"),
    ]


def make_quality_metrics(llm_score: float, match_score: float) -> list[EvalMetric]:
    """生成质量层指标。llm_score: 0-1, match_score: 期望输出匹配度 0-1。"""
    return [
        EvalMetric(name="llm_judge_score", layer=MetricLayer.QUALITY,
                   value=llm_score, threshold=0.7, direction="higher"),
        EvalMetric(name="output_match", layer=MetricLayer.QUALITY,
                   value=match_score, threshold=0.8, direction="higher"),
    ]


def make_value_metrics(task_completed: bool, user_satisfaction: float, cost_cents: float) -> list[EvalMetric]:
    """生成价值层指标。"""
    return [
        EvalMetric(name="task_completed", layer=MetricLayer.VALUE,
                   value=1.0 if task_completed else 0.0, threshold=0.9, direction="higher"),
        EvalMetric(name="user_satisfaction", layer=MetricLayer.VALUE,
                   value=user_satisfaction, threshold=0.8, direction="higher"),
        EvalMetric(name="cost_efficiency", layer=MetricLayer.VALUE,
                   value=1.0 / max(cost_cents, 0.01), threshold=0.02, direction="higher"),
    ]