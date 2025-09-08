import ast
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

def parse_svo_list(file_path="svo_list.txt"):
    """Read one (subject, verb, object) tuple per line."""
    svos = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                svos.append(ast.literal_eval(line))
    return svos


def build_svo_multidigraph(svos):
    """
    Parallel edges per (subj, verb, obj), keep 'count' and 'negated'.
    Node attribute 'count' = how many times the node appears across SVOs.
    """
    Gm = nx.MultiDiGraph()
    edge_dict = defaultdict(lambda: {"count": 0, "negated": False})
    node_count = defaultdict(int)

    for subj, verb, obj in svos:
        node_count[subj] += 1
        node_count[obj] += 1
        key = (subj, verb, obj)
        edge_dict[key]["count"] += 1
        if str(verb).startswith("!"):
            edge_dict[key]["negated"] = True

    for n, cnt in node_count.items():
        Gm.add_node(n, label=n, count=cnt)

    for (u, verb, v), data in edge_dict.items():
        Gm.add_edge(
            u, v,
            label=f"{verb} ({data['count']})",
            count=data["count"],
            negated=data["negated"],
        )
    return Gm

def collapse_to_digraph(Gm: nx.MultiDiGraph) -> nx.DiGraph:
    """
    Collapse parallel edges u->v by summing 'count'.
    -> weight  = total interaction count
    -> length  = 1/weight (shortest paths denote strong ties)
    """
    G = nx.DiGraph()
    G.add_nodes_from(Gm.nodes(data=True))

    pair_strength = defaultdict(int)
    for u, v, d in Gm.edges(data=True):
        pair_strength[(u, v)] += int(d.get("count", 1))

    for (u, v), total in pair_strength.items():
        w = float(total)
        G.add_edge(u, v, weight=w, length=1.0 / w)

    return G


#centralities and csv
def compute_centralities(G: nx.DiGraph):
    """
    Returns:
      bet  : betweenness centrality (weighted by 'length')
      deg  : degree centrality (undirected notion over DiGraph)
      indeg_c, outdeg_c : in/out degree centralities
      deg_counts, indeg_counts, outdeg_counts : raw degree counts
      freq : node frequency (from SVO appearances)
      strength : sum of incident edge weights (in + out)
    """
    
    #Betweenness centralities
    bet = nx.betweenness_centrality(G, weight="length", normalized=True)
    #Degree centralities
    deg  = nx.degree_centrality(G)
    indeg_c  = nx.in_degree_centrality(G) 
    outdeg_c = nx.out_degree_centrality(G)
    #degree counts
    deg_counts   = dict(G.degree())
    indeg_counts = dict(G.in_degree())
    outdeg_counts= dict(G.out_degree())
    #Node frequency
    freq = nx.get_node_attributes(G, "count")
    #Strength
    strength = {n: 0.0 for n in G.nodes()}
    for u, v, d in G.edges(data=True):
        w = float(d.get("weight", 1.0))
        strength[u] += w
        strength[v] += w

    return (bet, deg, indeg_c, outdeg_c,
            deg_counts, indeg_counts, outdeg_counts,
            freq, strength)

def save_centrality_csv(
    G,
    bet, deg, indeg_c, outdeg_c,
    deg_counts, indeg_counts, outdeg_counts,
    freq, strength,
    out_csv="centrality_summary.csv"
):
    rows = []
    for n in G.nodes():
        rows.append({
            "node": n,
            "betweenness": bet.get(n, 0.0),
            "degree_centrality": deg.get(n, 0.0),
            "in_degree_centrality": indeg_c.get(n, 0.0),
            "out_degree_centrality": outdeg_c.get(n, 0.0),
            "degree": deg_counts.get(n, 0),
            "in_degree": indeg_counts.get(n, 0),
            "out_degree": outdeg_counts.get(n, 0),
            "node_frequency": freq.get(n, 0),
            "interaction_strength": strength.get(n, 0.0),
        })
    #Sort by betweenness for convenience
    rows.sort(key=lambda r: r["betweenness"], reverse=True)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved centrality table at {Path(out_csv).resolve()}\n")
    return rows


#visaulise
def _add_topk_legend(ax, rows_sorted, metric_key="betweenness", k=15, loc="left"):
    """External legend for top-k nodes by metric_key; loc='left' or 'right'."""
    lines = [f"{i+1}. {r['node']} — {r[metric_key]:.4f}"
             for i, r in enumerate(rows_sorted[:k])]
    text = "\n".join(lines)
    if loc == "left":
        xy = (0.02, 0.98); ha = "left"
    else:
        xy = (0.98, 0.98); ha = "right"
    ax.annotate(
        text,
        xy=xy, xycoords="axes fraction",
        ha=ha, va="top",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#999", alpha=0.9)
    )

def _draw_metric_figure(
    G: nx.DiGraph,
    metric_values: dict,
    freq: dict,
    rows_sorted,
    metric_name: str,
    metric_key: str,
    out_png: str,
    label_top_k: int = 15,
    min_degree: int = 2,
    seed: int = 7,
    k: float = 0.5,
    legend_side: str = "left",  
):
    #filter low-degree nodes for readability
    keep = [n for n in G.nodes() if G.degree(n) >= min_degree]
    H = G.subgraph(keep).copy()
    if H.number_of_nodes() == 0:
        print(f"Nothing to draw for {metric_name}."); return

    #spring layout (natural look, not circular), reproducible
    pos = nx.spring_layout(H, seed=seed, k=k, weight="weight")

    vals = np.array([metric_values.get(n, 0.0) for n in H.nodes()], dtype=float)
    lo, hi = np.percentile(vals, [5, 97])
    if hi <= lo:
        lo, hi = float(vals.min()), float(vals.max() + 1e-9)

    cmap = plt.cm.plasma
    norm = plt.Normalize(vmin=lo, vmax=hi)
    node_colors = [cmap(norm(metric_values.get(n, 0.0))) for n in H.nodes()]

    #sizes = node frequency
    fvals = np.array([freq.get(n, 1) for n in H.nodes()], dtype=float)
    sizes = 200 + 40 * np.sqrt(fvals)

    fig, ax = plt.subplots(figsize=(14, 10), dpi=180)
    ax.set_title(f"{metric_name} (spring layout)", pad=10)

    nx.draw_networkx_edges(H, pos, ax=ax, alpha=0.25, width=0.8,
                           edge_color="#b0b0b0", arrows=False)
    nx.draw_networkx_nodes(H, pos, ax=ax,
                           node_color=node_colors, node_size=sizes,
                           linewidths=0.4, edgecolors="#333")

    #label only the top-k nodes by this metric
    top_nodes = [r["node"] for r in rows_sorted[:label_top_k] if r["node"] in H.nodes()]
    labels = {n: n for n in top_nodes}
    nx.draw_networkx_labels(H, pos, labels=labels, ax=ax,
                            font_size=9, font_color="black")

    #colorbar on the right
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(metric_name)

    #external legend on the left to avoid overlaps
    _add_topk_legend(ax, rows_sorted, metric_key=metric_key, k=label_top_k, loc=legend_side)

    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    print(f"Saved figure at {Path(out_png).resolve()}\n")


if __name__ == "__main__":
    #load & build
    svos = parse_svo_list("svo_list.txt")
    G_multi = build_svo_multidigraph(svos)
    G = collapse_to_digraph(G_multi)

    #largest weakly connected component for clearer plots
    if G.number_of_nodes() > 0:
        lcc_nodes = max(nx.weakly_connected_components(G), key=len)
        G = G.subgraph(lcc_nodes).copy()

    #compute centralities
    (bet, deg, indeg_c, outdeg_c,
     deg_counts, indeg_counts, outdeg_counts,
     freq, strength) = compute_centralities(G)

    #save CSV
    rows = save_centrality_csv(
        G,
        bet, deg, indeg_c, outdeg_c,
        deg_counts, indeg_counts, outdeg_counts,
        freq, strength,
        out_csv="centrality_summary.csv"
    )

    #plots
    #Betweenness centrality
    rows_by_bet = sorted(rows, key=lambda r: r["betweenness"], reverse=True)
    _draw_metric_figure(
        G,
        metric_values=bet,
        freq=freq,
        rows_sorted=rows_by_bet,
        metric_name="Betweenness Centrality",
        metric_key="betweenness",
        out_png="betweenness_spring.png",
        label_top_k=15,
        min_degree=2,
        seed=7,
        k=0.5,
        legend_side="left",
    )

    #Degree centrality
    rows_by_deg = sorted(rows, key=lambda r: r["degree_centrality"], reverse=True)
    _draw_metric_figure(
        G,
        metric_values=deg,
        freq=freq,
        rows_sorted=rows_by_deg,
        metric_name="Degree Centrality",
        metric_key="degree_centrality",
        out_png="degree_centrality_spring.png",
        label_top_k=15,
        min_degree=2,
        seed=7,
        k=0.5,
        legend_side="left",
    )
