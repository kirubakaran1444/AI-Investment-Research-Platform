"""NetworkX Knowledge Graph store with JSON persistence (Neo4j-ready interface)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx

from investment_research.knowledge_graph.extractor import (
    detect_contradictions,
    extract_entities_and_relations,
)


class KnowledgeGraphStore:
    """Local persistent NetworkX financial knowledge graph."""

    def __init__(self, storage_path: str) -> None:
        self.storage_path = Path(storage_path)
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self.load()

    def load(self) -> None:
        if not self.storage_path.exists():
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self.graph = nx.node_link_graph(data, directed=True, multigraph=True)
        except (
            json.JSONDecodeError,
            OSError,
            nx.NetworkXError,
            TypeError,
            ValueError,
        ):
            self.graph = nx.MultiDiGraph()

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(self.graph)
        self.storage_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def ingest_document(
        self,
        text: str,
        company_name: str,
        company_id: str,
        period: str,
        document_id: str,
        filename: str,
    ) -> dict[str, int]:
        entities, relations = extract_entities_and_relations(
            text=text,
            company_name=company_name,
            company_id=company_id,
            period=period,
            document_id=document_id,
            filename=filename,
        )
        for ent in entities:
            eid = ent["id"]
            attrs = {k: v for k, v in ent.items() if k != "id"}
            if self.graph.has_node(eid):
                self.graph.nodes[eid].update(attrs)
            else:
                self.graph.add_node(eid, **attrs)

        for rel in relations:
            self.graph.add_edge(
                rel["source"],
                rel["target"],
                key=f"{rel['relation']}:{document_id}",
                relation=rel["relation"],
                document_id=rel["document_id"],
                filename=rel["filename"],
                period=rel["period"],
            )
        self.save()
        return {"entities_added": len(entities), "relations_added": len(relations)}

    def remove_document(self, document_id: str) -> None:
        to_remove_edges = [
            (u, v, k)
            for u, v, k, data in self.graph.edges(keys=True, data=True)
            if data.get("document_id") == document_id
        ]
        self.graph.remove_edges_from(to_remove_edges)
        isolated_metrics = [
            n
            for n, data in self.graph.nodes(data=True)
            if data.get("type") == "Metric" and self.graph.degree(n) == 0
        ]
        self.graph.remove_nodes_from(isolated_metrics)
        self.save()

    def list_entities(self, entity_type: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for nid, data in self.graph.nodes(data=True):
            if entity_type and data.get("type", "").lower() != entity_type.lower():
                continue
            out.append({"id": nid, **data})
        return out

    def list_relationships(self, relation: str | None = None) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for u, v, data in self.graph.edges(data=True):
            if relation and data.get("relation", "").lower() != relation.lower():
                continue
            out.append(
                {
                    "source": u,
                    "source_label": self.graph.nodes[u].get("label", u),
                    "target": v,
                    "target_label": self.graph.nodes[v].get("label", v),
                    **data,
                }
            )
        return out

    def query_entity(self, term: str) -> dict[str, Any]:
        needle = term.lower().strip()
        matched = [
            n for n, d in self.graph.nodes(data=True) if needle in str(d.get("label", n)).lower()
        ]
        edges: list[dict[str, Any]] = []
        for nid in matched:
            for u, v, d in self.graph.out_edges(nid, data=True):
                edges.append(
                    {
                        "source_label": self.graph.nodes[u].get("label", u),
                        "relation": d.get("relation"),
                        "target_label": self.graph.nodes[v].get("label", v),
                        "filename": d.get("filename"),
                        "period": d.get("period"),
                    }
                )
            for u, v, d in self.graph.in_edges(nid, data=True):
                edges.append(
                    {
                        "source_label": self.graph.nodes[u].get("label", u),
                        "relation": d.get("relation"),
                        "target_label": self.graph.nodes[v].get("label", v),
                        "filename": d.get("filename"),
                        "period": d.get("period"),
                    }
                )
        return {
            "query": term,
            "matched_nodes": [{"id": n, **self.graph.nodes[n]} for n in matched],
            "relationships": edges,
        }

    def get_contradictions(self, company_filter: str | None = None) -> list[dict[str, Any]]:
        metrics = self.list_entities(entity_type="Metric")
        if company_filter:
            needle = company_filter.lower()
            metrics = [m for m in metrics if needle in str(m.get("company_name", "")).lower()]
        return detect_contradictions(metrics)

    def stats(self) -> dict[str, int]:
        return {
            "node_count": self.graph.number_of_nodes(),
            "edge_count": self.graph.number_of_edges(),
            "contradiction_count": len(self.get_contradictions()),
        }
