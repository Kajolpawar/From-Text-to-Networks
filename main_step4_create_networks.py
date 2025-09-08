from pyvis.network import Network
import networkx as nx
import ast
from collections import defaultdict

def parse_svo_list(file_path):
    svos = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                svos.append(ast.literal_eval(line.strip()))
    return svos

def get_edge_color(verb, direction="outgoing"):
    #Negated verb detection
    is_negated = verb.startswith("!")
    if is_negated:
        return "red"
    return "blue" if direction == "outgoing" else "orange"

def build_svo_graph(svos):
    G = nx.MultiDiGraph()
    edge_dict = defaultdict(lambda: {"count": 0, "negated": False})
    node_count = defaultdict(int)

    for subj, verb, obj in svos:
        subj_norm, obj_norm = subj, obj
        node_count[subj_norm] += 1
        node_count[obj_norm] += 1

        is_negated = verb.startswith("!")
        # Keep the verb as-is (with ! if present)
        edge_key = (subj_norm, verb, obj_norm)
        edge_dict[edge_key]["count"] += 1
        if is_negated:
            edge_dict[edge_key]["negated"] = True

    for node, count in node_count.items():
        G.add_node(node, label=node, count=count)

    for (subj, verb, obj), data in edge_dict.items():
        G.add_edge(
            subj,
            obj,
            label=f"{verb} ({data['count']})",
            title=f"Verb: {verb} (Count: {data['count']})",
            count=data["count"],
            negated=data["negated"]
        )

    return G

def get_top_actors(G, top_n=5):
    node_counts = nx.get_node_attributes(G, "count")
    sorted_nodes = sorted(node_counts.items(), key=lambda x: x[1], reverse=True)
    return [node for node, _ in sorted_nodes[:top_n]]

def create_ego_network(G, actor, output_html):
    # Collect nodes
    ego_nodes = set([actor])
    for _, v in G.edges(actor):  #outgoing
        ego_nodes.add(v)
    for u, _ in G.in_edges(actor):  #incoming
        ego_nodes.add(u)

    # Extract only edges directly connected to the main actors
    ego_edges = [
        (src, dst, key, data)
        for src, dst, key, data in G.edges(keys=True, data=True)
        if src == actor or dst == actor
    ]

    ego_subgraph = nx.MultiDiGraph()
    ego_subgraph.add_nodes_from([(n, G.nodes[n]) for n in ego_nodes])
    for src, dst, key, data in ego_edges:
        ego_subgraph.add_edge(src, dst, key=key, **data)

    net = Network(height="700px", width="100%", directed=True, notebook=False)
    net.force_atlas_2based(gravity=-50)

    main_size = 100
    other_size = 30

    for node, data in ego_subgraph.nodes(data=True):
        size = main_size if node == actor else other_size
        font_size = 50 if node == actor else 25
        net.add_node(
            node,
            label=node if node != actor else f"{node} (MAIN)",
            size=size,
            title=f"Count: {data.get('count', 1)}",
            font={'size': font_size},
            color="red" if node == actor else None
        )

    for src, dst, key, data in ego_subgraph.edges(keys=True, data=True):
        is_negated = data.get("negated", False)
        if src == actor:
            color = "red" if is_negated else "blue"  #outgoing
        else: 
            color = "orange" if is_negated else "green"  #incoming

        net.add_edge(
            src,
            dst,
            title=data['label'],
            label=data['label'],
            arrows='to',
            color=color
        )

    net.write_html(output_html)
    print(f"\nEgo network for '{actor}' saved as {output_html}")



def create_interactive_graph(G, output_html="interactive_graph.html", min_degree=2):
    nodes_to_keep = [node for node in G.nodes if G.degree(node) >= min_degree]
    G = G.subgraph(nodes_to_keep)

    net = Network(height="850px", width="100%", directed=True, notebook=False)
    net.force_atlas_2based(gravity=-50)

    max_count = max(nx.get_node_attributes(G, 'count').values()) if G.nodes else 1

    for node, data in G.nodes(data=True):
        size = 15 + (data['count'] / max_count) * 80
        font_size = 20 + (data['count'] / max_count) * 40
        net.add_node(
            node,
            label=f"{node} ({data['count']})",
            size=size,
            title=f"Count: {data['count']}",
            font={'size': font_size}
        )

    for src, dst, key, data in G.edges(keys=True, data=True):
        color = "red" if data.get("negated", False) else "blue"
        net.add_edge(
            src,
            dst,
            title=data['label'],
            label=data['label'], 
            arrows='to',
            color=color
        )
    net.write_html(output_html)
    print(f"\nInteractive graph saved as {output_html}")

#main
if __name__ == "__main__":
    svos = parse_svo_list("svo_list.txt")
    G = build_svo_graph(svos)
    
    #Full network view
    create_interactive_graph(G, output_html="interactive_graph_full.html", min_degree=2)

    #Top 5 (ego) actors
    top_actors = get_top_actors(G)
    print("\nTop 5 actors:", top_actors)

    # Generate individual ego-networks
    for actor in top_actors:
        create_ego_network(G, actor, output_html=f"ego_network_{actor}.html")

