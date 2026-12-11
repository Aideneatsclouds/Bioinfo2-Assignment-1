import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
from scipy.stats import spearmanr
import streamlit as st

from src.assignment1.conservation import conservation_score, sp_score
from src.assignment1.network_analysis import generate_network, get_centralities

DATA_DIR = Path("data/mapk1_assignment1")

CENTRALITY_COLS = ["degree", "betweenness", "closeness", "eigenvector", "pagerank"]
CENTRALITY_LABELS = {
    "degree": "Degree Centrality (Hubs)",
    "betweenness": "Betweenness Centrality (Connectors / Bridges)",
    "closeness": "Closeness Centrality (Rapid Reachability)",
    "eigenvector": "Eigenvector Centrality (Connected to Hubs)",
    "pagerank": "PageRank Centrality (Link & Neighbour Importance)",
}


@st.cache_data
def _load_raw_json_and_csv(data_dir_str: str) -> dict[str, Any]:
    data_dir = Path(data_dir_str)
    with (data_dir / "dataset_bundle.json").open("r", encoding="utf-8") as f:
        bundle = json.load(f)
    with (data_dir / "conservation_results.json").open("r", encoding="utf-8") as f:
        conservation_data = json.load(f)
    interactions_df = pd.read_csv(data_dir / "subnetwork_21_interactions.csv")
    return {
        "bundle": bundle,
        "conservation_data": conservation_data,
        "interactions_df": interactions_df,
    }

PINK_BG = "#F7D9E2"
YELLOW_CARD = "#F6F2B8"
SOFT_PINK_NODE = "#F3A6BD"
SOFT_YELLOW_NODE = "#EFE894"
DARK_INK = "#2D1E24"
MUTED_LINE = "#6E535C"


def _plot_network(graph: nx.Graph, seed_protein: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 5.0), facecolor=YELLOW_CARD)
    ax.set_facecolor(YELLOW_CARD)
    pos = nx.spring_layout(graph, seed=42, k=0.65)
    degrees = dict(graph.degree())

    node_sizes = [250 + 85 * degrees.get(node, 0) for node in graph.nodes()]
    node_colors = [
        SOFT_PINK_NODE if node == seed_protein else SOFT_YELLOW_NODE
        for node in graph.nodes()
    ]

    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.65, width=1.2, edge_color=MUTED_LINE)
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors=DARK_INK,
        linewidths=1.2,
    )
    nx.draw_networkx_labels(
        graph, pos, ax=ax, font_size=8, font_weight="bold", font_color=DARK_INK
    )
    ax.set_title(
        f"{seed_protein} 21-Protein STRING Subnetwork (Score >= 0.7)",
        color=DARK_INK,
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.axis("off")
    fig.tight_layout()
    return fig


def _plot_column_conservation(col_rows: list[dict[str, Any]], gene: str) -> plt.Figure:
    col_df = pd.DataFrame(col_rows)
    fig, ax = plt.subplots(figsize=(8.0, 3.0), facecolor=YELLOW_CARD)
    ax.set_facecolor("#FFFDF2")
    ax.plot(col_df["position"], col_df["conservation"], color="#9E3B5B", linewidth=1.5)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Alignment Column Position", color=DARK_INK)
    ax.set_ylabel("Conservation (0-1)", color=DARK_INK)
    ax.set_title(
        f"Per-Column Conservation Across Alignment - {gene}",
        color=DARK_INK,
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.tick_params(colors=DARK_INK)
    ax.grid(alpha=0.3, color=MUTED_LINE)
    for spine in ax.spines.values():
        spine.set_edgecolor(DARK_INK)
    fig.tight_layout()
    return fig


def _plot_centrality_vs_conservation(
    merged_df: pd.DataFrame,
    metric: str,
    seed_protein: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.0, 4.2), facecolor=YELLOW_CARD)
    ax.set_facecolor("#FFFDF2")
    x = merged_df[metric]
    y = merged_df["conservation_score"]

    ax.scatter(x, y, s=75, color=SOFT_YELLOW_NODE, edgecolors=DARK_INK, linewidths=1.0, zorder=3)
    seed_row = merged_df[merged_df["protein"] == seed_protein]
    if not seed_row.empty:
        ax.scatter(
            seed_row[metric],
            seed_row["conservation_score"],
            s=110,
            color=SOFT_PINK_NODE,
            edgecolors=DARK_INK,
            linewidths=1.2,
            zorder=4,
            label=f"Seed ({seed_protein})",
        )

    for _, row in merged_df.iterrows():
        ax.annotate(
            row["protein"],
            (row[metric], row["conservation_score"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7.5,
            color=DARK_INK,
        )

    ax.set_xlabel(CENTRALITY_LABELS.get(metric, metric), color=DARK_INK)
    ax.set_ylabel("Family Conservation Score", color=DARK_INK)
    ax.set_title(
        f"Conservation vs. {CENTRALITY_LABELS.get(metric, metric)}",
        color=DARK_INK,
        loc="left",
        fontsize=11,
        fontweight="bold",
    )
    ax.tick_params(colors=DARK_INK)
    ax.grid(alpha=0.3, color=MUTED_LINE)
    for spine in ax.spines.values():
        spine.set_edgecolor(DARK_INK)
    if not seed_row.empty:
        ax.legend(loc="best", fontsize=8, facecolor=PINK_BG, edgecolor=DARK_INK)
    fig.tight_layout()
    return fig

def _plot_network(graph: nx.Graph, seed_protein: str) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    pos = nx.spring_layout(graph, seed=42, k=0.65)
    degrees = dict(graph.degree())

    node_sizes = [250 + 85 * degrees.get(node, 0) for node in graph.nodes()]
    node_colors = [
        "#f4a6b8" if node == seed_protein else "#b7d7b0"
        for node in graph.nodes()
    ]

    nx.draw_networkx_edges(graph, pos, ax=ax, alpha=0.45, width=1.2, edge_color="#7a7a7a")
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="#3b3b3b",
        linewidths=1.0,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8, font_weight="bold")
    ax.set_title(f"{seed_protein} 21-Protein STRING Subnetwork (Score >= 0.7)")
    ax.axis("off")
    fig.tight_layout()
    return fig


def _plot_column_conservation(col_rows: list[dict[str, Any]], gene: str) -> plt.Figure:
    col_df = pd.DataFrame(col_rows)
    fig, ax = plt.subplots(figsize=(8.0, 3.0))
    ax.plot(col_df["position"], col_df["conservation"], color="#4e8969", linewidth=1.2)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Alignment Column Position")
    ax.set_ylabel("Conservation (0-1)")
    ax.set_title(f"Per-Column Conservation Across Alignment - {gene}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_centrality_vs_conservation(
    merged_df: pd.DataFrame,
    metric: str,
    seed_protein: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    x = merged_df[metric]
    y = merged_df["conservation_score"]

    ax.scatter(x, y, s=70, color="#7aa874", edgecolors="#2f4830", zorder=3)
    seed_row = merged_df[merged_df["protein"] == seed_protein]
    if not seed_row.empty:
        ax.scatter(
            seed_row[metric],
            seed_row["conservation_score"],
            s=105,
            color="#e58fa3",
            edgecolors="#5a2634",
            zorder=4,
            label=f"Seed ({seed_protein})",
        )

    for _, row in merged_df.iterrows():
        ax.annotate(
            row["protein"],
            (row[metric], row["conservation_score"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=7.5,
        )

    ax.set_xlabel(CENTRALITY_LABELS.get(metric, metric))
    ax.set_ylabel("Family Conservation Score")
    ax.set_title(f"Conservation vs. {CENTRALITY_LABELS.get(metric, metric)}")
    ax.grid(alpha=0.25)
    if not seed_row.empty:
        ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def render_conservation_connectivity_page() -> None:
    """Render the Assignment 1 Streamlit page from cached data."""
    try:
        raw = _load_raw_json_and_csv(str(DATA_DIR))
        bundle = raw["bundle"]
        conservation_data = raw["conservation_data"]
        interactions_df = raw["interactions_df"]

        seed = bundle.get("seed_protein", "MAPK1")
        retrieval_date = bundle.get("retrieval_date", "Unknown")
        proteins_21 = bundle.get("proteins_21", [])

        graph = generate_network(interactions_df, all_proteins=proteins_21)
        cent_df = get_centralities(graph)

        cons_rows = []
        for gene in proteins_21:
            p_info = conservation_data.get("proteins", {}).get(gene, {})
            cons_rows.append(
                {
                    "protein": gene,
                    "num_species": p_info.get("num_species", 0),
                    "alignment_length": p_info.get("alignment_length", 0),
                    "sp_score": p_info.get("sp_score", 0),
                    "conservation_score": p_info.get("conservation_score", 0.0),
                }
            )
        merged_df = cent_df.merge(pd.DataFrame(cons_rows), on="protein", how="left")

        st.title("Protein Connectivity vs. Sequence Conservation")
        st.caption(
            f"Seed protein: **{seed}** (matric digit `3`) | "
            f"Cached retrieval date: **{retrieval_date}** | Offline mode enabled"
        )

        # 1. PPI Data Information
        st.header("1. PPI Data Information")
        c1, c2, c3 = st.columns(3)
        c1.metric("Nodes (Proteins)", graph.number_of_nodes())
        c2.metric("Edges (Interactions >= 0.7)", graph.number_of_edges())
        c3.metric("Seed Protein", seed)

        col_net, col_tbl = st.columns([1.15, 1])
        with col_net:
            fig_net = _plot_network(graph, seed)
            st.pyplot(fig_net)
            plt.close(fig_net)
        with col_tbl:
            st.subheader("STRING Subnetwork Interactions")
            display_cols = [
                col
                for col in ["preferredName_A", "preferredName_B", "score", "escore", "dscore", "tscore"]
                if col in interactions_df.columns
            ]
            st.dataframe(interactions_df[display_cols], height=360)

        # 2. Centrality Measures
        st.header("2. Centrality Measures")
        st.dataframe(cent_df)
        with st.expander("How to interpret the five centrality measures"):
            st.markdown(
                "- **Degree:** Number of direct interaction partners (hubs in the 21-protein network).\n"
                "- **Betweenness:** How often a protein lies on shortest paths between other proteins (bridging role).\n"
                "- **Closeness:** Average shortest-path proximity to all other nodes (fast signalling reach).\n"
                "- **Eigenvector:** Influence weighted by connection to other well-connected proteins.\n"
                "- **PageRank:** Importance from incoming/neighbour links and how central those neighbours are."
            )

        # 3. Sequence Alignment & Conservation
        st.header("3. Sequence Alignment & Per-Column Conservation")
        selected_gene = st.selectbox(
            "Choose a protein from the 21-protein set:",
            options=proteins_21,
            index=0,
        )
        gene_cons = conservation_data["proteins"][selected_gene]
        aligned_seqs = [entry["aligned_seq"] for entry in gene_cons.get("aligned_sequences", [])]
        live_sp = sp_score(aligned_seqs)
        live_cons = conservation_score(aligned_seqs)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Species Count", gene_cons["num_species"])
        m2.metric("Alignment Length", gene_cons["alignment_length"])
        m3.metric("Sum-of-Pairs Score", live_sp)
        m4.metric("Conservation Score", f"{live_cons:.4f}")

        fig_col = _plot_column_conservation(gene_cons["columns"], selected_gene)
        st.pyplot(fig_col)
        plt.close(fig_col)

        st.subheader("Multiple Sequence Alignment (FASTA-like View)")
        fasta_lines = [
            f">{entry['species']}\n{entry['aligned_seq']}"
            for entry in gene_cons.get("aligned_sequences", [])
        ]
        st.code("\n\n".join(fasta_lines), language="text")

        # 4. Analysis & Interpretation
        st.header("4. Analysis & Interpretation")
        chosen_metric = st.selectbox(
            "Choose a centrality measure for the scatter plot:",
            options=CENTRALITY_COLS,
            format_func=lambda k: CENTRALITY_LABELS[k],
        )
        fig_sc = _plot_centrality_vs_conservation(merged_df, chosen_metric, seed)
        st.pyplot(fig_sc)
        plt.close(fig_sc)

        spearman_rows = []
        for metric in CENTRALITY_COLS:
            stat, p_val = spearmanr(merged_df[metric], merged_df["conservation_score"])
            spearman_rows.append(
                {
                    "centrality": CENTRALITY_LABELS[metric],
                    "spearman_rho": round(float(stat), 4) if pd.notna(stat) else None,
                    "p_value": round(float(p_val), 4) if pd.notna(p_val) else None,
                }
            )
        st.subheader("Spearman Rank Correlation Across All Five Centralities")
        st.dataframe(pd.DataFrame(spearman_rows), hide_index=True)

        st.subheader("Biological Interpretation")
        st.markdown(
            "In this **MAPK1**-centred 21-protein subnetwork (STRING score at least 0.7), well-connected hubs are not "
            "uniformly more conserved than less connected partners. Because all 20 partners were pre-selected as "
            "high-confidence MAPK1 interactors with reviewed homologs across at least three vertebrate/model "
            "species, conservation scores across the set are already high and relatively close, yielding weak or "
            "non-significant rank correlations across degree, betweenness, closeness, eigenvector, and PageRank.\n\n"
            "**Why this result may not hold in general:**\n"
            "1. **Selection and network-boundary bias:** Restricting the network to 21 high-confidence partners of "
            "one kinase creates a dense local cluster with compressed centrality and conservation ranges rather than "
            "sampling diverse low- and high-degree proteins across the whole proteome.\n"
            "2. **Alignment and database artifacts:** STRING combined scores blend experimental, curated, and "
            "text-mining evidence (functional links rather than direct physical binding), while sequence length "
            "differences and gap handling in multiple sequence alignment can shift conservation estimates."
        )
    except Exception as exc:
        st.error(f"Error rendering Assignment 1 page: {type(exc).__name__}: {exc}")
        st.exception(exc)