#!/usr/bin/env python
import networkx as nx
import argparse
import os
import matplotlib
from cuckoo_visualization import CuckooSearchVisualization

def main():
    parser = argparse.ArgumentParser(description='Visualize Cuckoo Search Algorithm')
    parser.add_argument('--num_nests', type=int, default=25, help='Number of nests (solutions)')
    parser.add_argument('--max_iterations', type=int, default=50, help='Maximum number of iterations')
    parser.add_argument('--beta', type=float, default=1.5, help='Levy flight parameter (1.5-3.0 recommended)')
    parser.add_argument('--pa', type=float, default=0.25, help='Probability of abandonment (discovery rate)')
    parser.add_argument('--interval', type=int, default=200, help='Animation interval in milliseconds')
    parser.add_argument('--static', action='store_true', help='Run static visualization instead of animation')
    parser.add_argument('--save', action='store_true', help='Save the visualization to a file')
    parser.add_argument('--output', type=str, default='cuckoo_visualization.png', help='Output file name for saved visualization')
    parser.add_argument('--custom_graph', action='store_true', help='Use a custom graph input')
    
    args = parser.parse_args()
    
    # Set up the backend for saving if requested
    if args.save:
        matplotlib.use('Agg')
    
    # Create graph - either the default example or a custom one
    if args.custom_graph:
        G = create_custom_graph()
    else:
        G = create_example_graph()
    
    # Create the visualization object
    vis = CuckooSearchVisualization(
        G=G, 
        num_nests=args.num_nests,
        max_iterations=args.max_iterations,
        beta=args.beta,
        pa=args.pa,
        interval=args.interval
    )
    
    # Run the appropriate visualization mode
    if args.static:
        print("Running static visualization...")
        if args.save:
            vis.run_static_visualization(save=True, filename=args.output)
        else:
            vis.run_static_visualization()
    else:
        print("Running animated visualization...")
        if args.save:
            vis.run_visualization(save=True, filename=args.output)
        else:
            vis.run_visualization()
    
    if args.save:
        print(f"Visualization saved to {os.path.abspath(args.output)}")

def create_example_graph():
    """Create the example graph used in the default case"""
    G = nx.DiGraph()
    
    # Add nodes to the graph
    for i in range(11):
        G.add_node(i)
        
    edges = [(0, 1,{'weight': 1}), (1, 3,{'weight': 2}), (1, 2,{'weight': 1}),(2, 4,{'weight': 2}),
            (3, 2,{'weight': 2}),(3, 4,{'weight': 1}),(3, 5,{'weight': 2}),(3, 7,{'weight': 4}),
            (4, 5,{'weight': 1}),(4, 6,{'weight': 2}),(5, 7,{'weight': 2}),(5, 8,{'weight': 3}),
            (6, 7,{'weight': 1}),(7, 9,{'weight': 2}),(8, 10,{'weight': 2}),(9, 10,{'weight': 1})]
    
    G.add_edges_from(edges)
    return G

def create_custom_graph():
    """Create a custom graph based on user input"""
    print("Creating a custom graph. You'll need to specify nodes and edges.")
    
    G = nx.DiGraph()
    
    # Get number of nodes
    num_nodes = int(input("Enter number of nodes: "))
    
    # Add nodes
    for i in range(num_nodes):
        G.add_node(i)
        
    # Get edges
    print("Now enter the edges. For each edge, provide source, target, and weight.")
    print("Enter 'done' when finished.")
    
    edges = []
    while True:
        edge_input = input("Enter edge (format: source,target,weight) or 'done': ")
        if edge_input.lower() == 'done':
            break
            
        try:
            source, target, weight = edge_input.split(',')
            edges.append((int(source), int(target), {'weight': float(weight)}))
            print(f"Added edge: {source} -> {target} with weight {weight}")
        except ValueError:
            print("Invalid format. Use source,target,weight (e.g., 0,1,2.5)")
            
    G.add_edges_from(edges)
    
    # Verify
    print(f"Created graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")
    return G

if __name__ == "__main__":
    main() 