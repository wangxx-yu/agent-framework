"""DAG dependency graph — validation, topological sort, parallel grouping."""

## 文件职责：DAG 依赖图：环形检测、拓扑排序、并行执行分组
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class DAGNode:
    """DAG 节点：对应于一个 SubTask。"""
    id: str
    description: str = ""
    depends_on: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DAGResult:
    """DAG 分析结果。"""
    valid: bool
    nodes: list[str]                    # 所有节点 ID（拓扑序）
    levels: list[list[str]]             # 并行执行层级：同层内可并行
    cycles: list[list[str]] | None = None  # 若存在环，列出检测到的环
    error: str | None = None


class DAGValidator:
    """DAG 依赖图分析与验证。"""

    @staticmethod
    def validate(nodes: list[DAGNode]) -> DAGResult:
        """验证 DAG 无环，并返回拓扑序和并行层级。"""
        # 构建邻接表（dep -> dependent）和入度计数
        adj: dict[str, list[str]] = defaultdict(list)
        in_degree: dict[str, int] = defaultdict(int)
        node_ids = {n.id for n in nodes}

        # 检查依赖是否引用了不存在的节点
        missing_deps: list[str] = []
        for node in nodes:
            for dep_id in node.depends_on:
                if dep_id not in node_ids:
                    missing_deps.append(f"{node.id} depends on missing node: {dep_id}")
                adj[dep_id].append(node.id)
                in_degree[node.id] += 1

        if missing_deps:
            return DAGResult(
                valid=False,
                nodes=[],
                levels=[],
                error="; ".join(missing_deps),
            )

        # Kahn 算法：拓扑排序 + 层级分组
        queue: deque[str] = deque()
        for nid in node_ids:
            if in_degree[nid] == 0:
                queue.append(nid)

        topological_order: list[str] = []
        levels: list[list[str]] = []
        processed = 0

        while queue:
            level: list[str] = []
            for _ in range(len(queue)):
                nid = queue.popleft()
                topological_order.append(nid)
                level.append(nid)
                processed += 1
                for neighbor in adj[nid]:
                    in_degree[neighbor] -= 1
                    if in_degree[neighbor] == 0:
                        queue.append(neighbor)
            if level:
                levels.append(level)

        # 若存在环（processed < total），检测环
        if processed < len(node_ids):
            cycles = DAGValidator._detect_cycles(nodes)
            return DAGResult(
                valid=False,
                nodes=topological_order,
                levels=levels,
                cycles=cycles,
                error=f"Cycle detected: {len(node_ids) - processed} nodes unreachable",
            )

        return DAGResult(valid=True, nodes=topological_order, levels=levels)

    @staticmethod
    def _detect_cycles(nodes: list[DAGNode]) -> list[list[str]]:
        """DFS 检测所有简单环。"""
        graph: dict[str, list[str]] = defaultdict(list)
        for node in nodes:
            for dep in node.depends_on:
                graph[dep].append(node.id)

        cycles: list[list[str]] = []
        visited: set[str] = set()
        rec_stack: set[str] = set()
        path: list[str] = []

        def dfs(node_id: str):
            visited.add(node_id)
            rec_stack.add(node_id)
            path.append(node_id)
            for neighbor in graph.get(node_id, []):
                if neighbor not in visited:
                    dfs(neighbor)
                elif neighbor in rec_stack:
                    # 找到环
                    cycle_start = path.index(neighbor)
                    cycles.append(path[cycle_start:] + [neighbor])
            path.pop()
            rec_stack.discard(node_id)

        for node in nodes:
            if node.id not in visited:
                dfs(node.id)

        return cycles

    @staticmethod
    def export_mermaid(nodes: list[DAGNode]) -> str:
        """导出 Mermaid 流程图。"""
        lines = ["graph TD"]
        for node in nodes:
            node_id_safe = node.id.replace(" ", "_").replace("-", "_")
            label = node.description or node.id
            lines.append(f"    {node_id_safe}[\"{label}\"]")
        for node in nodes:
            node_id_safe = node.id.replace(" ", "_").replace("-", "_")
            for dep_id in node.depends_on:
                dep_safe = dep_id.replace(" ", "_").replace("-", "_")
                lines.append(f"    {dep_safe} --> {node_id_safe}")
        return "\n".join(lines)

    @staticmethod
    def export_dot(nodes: list[DAGNode]) -> str:
        """导出 Graphviz DOT 格式。"""
        lines = ["digraph G {", "    rankdir=TB;"]
        for node in nodes:
            node_id_safe = node.id.replace(" ", "_").replace("-", "_")
            label = node.description or node.id
            lines.append(f"    {node_id_safe} [label=\"{label}\"];")
        for node in nodes:
            node_id_safe = node.id.replace(" ", "_").replace("-", "_")
            for dep_id in node.depends_on:
                dep_safe = dep_id.replace(" ", "_").replace("-", "_")
                lines.append(f"    {dep_safe} -> {node_id_safe};")
        lines.append("}")
        return "\n".join(lines)


def sub_tasks_to_dag_nodes(tasks: list) -> list[DAGNode]:
    """将 SubTask 列表转换为 DAGNode 列表。"""
    return [
        DAGNode(
            id=t.id,
            description=t.description,
            depends_on=list(t.depends_on),
            metadata={"assigned_role": t.assigned_role.value if hasattr(t, 'assigned_role') and t.assigned_role else None},
        )
        for t in tasks
    ]
