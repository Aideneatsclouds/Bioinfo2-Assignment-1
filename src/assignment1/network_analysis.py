import json
from pathlib import Path
from typing import Any
import networkx as nx
import pandas as pd


def generate_network(
    interactions_df: pd.DataFrame,
    all_proteins: list[str] | None = None,
    weight_col: str = "score",
) -> nx.Graph:
    """Build and return a NetworkX graph from the STRING interaction DataFrame."""
    graph = nx.Graph()

    if all_proteins:
        for protein in all_proteins:
            gene = str(protein).strip()
            if gene:
                graph.add_node(gene)

    if interactions_df is None or interactions_df.empty:
        return graph

    for _, row in interactions_df.iterrows():
        u = str(row.get("preferredName_A") or row.get("source") or "").strip()
        v = str(row.get("preferredName_B") or row.get("target") or "").strip()
        if not u or not v or u == v:
            continue

        score_val = pd.to_numeric(row.get(weight_col, 1.0), errors="coerce")
        edge_score = float(score_val) if pd.notna(score_val) else 1.0

        attrs: dict[str, Any] = {"score": edge_score}
        for col in ("escore", "dscore", "tscore", "ascore", "pscore", "nscore", "fscore"):
            if col in row and pd.notna(row[col]):
                attrs[col] = float(pd.to_numeric(row[col], errors="coerce"))

        if graph.has_edge(u, v):
            if edge_score > graph[u][v].get("score", -1.0):
                graph[u][v].update(attrs)
        else:
            graph.add_edge(u, v, **attrs)

    return graph


def get_centralities(network_graph: nx.Graph) -> pd.DataFrame:
    """Compute Degree, Betweenness, Closeness, Eigenvector, and PageRank for every node."""
    nodes = sorted(list(network_graph.nodes()))
    if not nodes:
        return pd.DataFrame(
            columns=["protein", "degree", "betweenness", "closeness", "eigenvector", "pagerank"]
        )

    # Unweighted topological centralities (standard for PPI partner/path/reachability roles)
    deg_cent = nx.degree_centrality(network_graph)
    raw_deg = dict(network_graph.degree())
    btw_cent = nx.betweenness_centrality(network_graph, normalized=True)
    cls_cent = nx.closeness_centrality(network_graph)
    pr_cent = nx.pagerank(network_graph, alpha=0.85)

    try:
        eig_cent = nx.eigenvector_centrality(network_graph, max_iter=1000, tol=1e-6)
    except nx.PowerIterationFailedConvergence:
        eig_cent = nx.eigenvector_centrality_numpy(network_graph)

    rows = []
    for node in nodes:
        rows.append(
            {
                "protein": node,
                "degree_count": int(raw_deg.get(node, 0)),
                "degree": round(float(deg_cent.get(node, 0.0)), 6),
                "betweenness": round(float(btw_cent.get(node, 0.0)), 6),
                "closeness": round(float(cls_cent.get(node, 0.0)), 6),
                "eigenvector": round(float(eig_cent.get(node, 0.0)), 6),
                "pagerank": round(float(pr_cent.get(node, 0.0)), 6),
            }
        )

    df = pd.DataFrame(rows)
    df = df.sort_values(by=["degree_count", "pagerank", "protein"], ascending=[False, False, True]).reset_index(drop=True)
    return df


def analyze_network_from_cache(
    subnetwork_csv: str | Path = "data/mapk1_assignment1/subnetwork_21_interactions.csv",
    bundle_json: str | Path = "data/mapk1_assignment1/dataset_bundle.json",
    output_csv: str | Path = "data/mapk1_assignment1/centrality_metrics.csv",
) -> tuple[nx.Graph, pd.DataFrame]:
    """Load cached subnetwork & 21-protein list, build graph, compute centralities, and save CSV."""
    all_proteins: list[str] | None = None
    bundle_file = Path(bundle_json)
    if bundle_file.exists():
        with bundle_file.open("r", encoding="utf-8") as f:
            bundle = json.load(f)
        all_proteins = bundle.get("proteins_21")

    df_interactions = pd.read_csv(subnetwork_csv)
    graph = generate_network(df_interactions, all_proteins=all_proteins)
    cent_df = get_centralities(graph)

    out_file = Path(output_csv)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    cent_df.to_csv(out_file, index=False)

    print(f"Graph built: {graph.number_of_nodes()} nodes, {graph.number_of_edges()} edges")
    print(cent_df.to_string(index=False))
    return graph, cent_df


if __name__ == "__main__":
    analyze_network_from_cache()