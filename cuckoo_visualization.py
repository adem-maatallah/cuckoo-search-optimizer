import matplotlib.pyplot as plt
import networkx as nx
import matplotlib.animation as animation
import numpy as np
from cuckoo_search import CuckooSearch, Cuckoo
import time
import random
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches
import os
import matplotlib

class CuckooSearchVisualization:
    def __init__(self, G, num_nests=25, max_iterations=50, beta=1.5, pa=0.25, interval=200):
        """
        Initialize the visualization for Cuckoo Search algorithm
        
        Parameters:
        -----------
        G : networkx.DiGraph
            The directed graph to solve
        num_nests : int
            Number of nests (solutions)
        max_iterations : int
            Maximum number of iterations
        beta : float
            Levy flight parameter (usually between 1 and 3)
        pa : float
            Probability of abandonment (discovery rate)
        interval : int
            Animation update interval in milliseconds
        """
        self.G = G
        self.num_nests = num_nests
        self.max_iterations = max_iterations
        self.beta = beta
        self.pa = pa
        self.interval = interval
        self.csa = None
        self.fig = None
        self.axes = {} # Dictionary to store all axes
        self.pos = None
        self.iteration_data = []
        self.fitness_data = []
        self.avg_fitness_data = []
        self.min_fitness_data = []
        self.abandoned_nests_data = []
        self.levy_jumps_data = []
        self.current_best_path = None
        self.current_iteration = 0
        self.path_lengths = []
        self.newly_abandoned = 0
        self.total_abandoned = 0
        
    def initialize_visualization(self):
        """Initialize the visualization figure and axes"""
        plt.style.use('ggplot')
        self.fig = plt.figure(figsize=(18, 12))
        self.fig.suptitle("Cuckoo Search Algorithm Visualization", fontsize=16, fontweight='bold')
        
        # Create a complex grid layout
        gs = GridSpec(3, 3, figure=self.fig)
        
        # Graph visualization (upper left, spans 2 rows)
        self.axes['graph'] = self.fig.add_subplot(gs[0:2, 0])
        self.axes['graph'].set_title("Graph and Best Path", fontweight='bold')
        
        # Convergence plot (upper middle)
        self.axes['convergence'] = self.fig.add_subplot(gs[0, 1])
        self.axes['convergence'].set_title("Fitness Convergence", fontweight='bold')
        self.axes['convergence'].set_xlabel("Iteration")
        self.axes['convergence'].set_ylabel("Fitness Value")
        self.axes['convergence'].grid(True)
        
        # Nest distribution (upper right)
        self.axes['distribution'] = self.fig.add_subplot(gs[0, 2])
        self.axes['distribution'].set_title("Fitness Distribution of Nests", fontweight='bold')
        self.axes['distribution'].set_xlabel("Nest Index")
        self.axes['distribution'].set_ylabel("Fitness Value")
        
        # Path length distribution (middle right)
        self.axes['path_length'] = self.fig.add_subplot(gs[1, 1])
        self.axes['path_length'].set_title("Path Length History", fontweight='bold')
        self.axes['path_length'].set_xlabel("Iteration")
        self.axes['path_length'].set_ylabel("Best Path Length")
        
        # Progress bar (middle right)
        self.axes['progress'] = self.fig.add_subplot(gs[1, 2])
        self.axes['progress'].set_title("Optimization Progress", fontweight='bold')
        self.axes['progress'].set_xlim(0, 100)
        self.axes['progress'].set_ylim(0, 1)
        self.axes['progress'].set_xlabel("Progress (%)")
        self.axes['progress'].get_yaxis().set_visible(False)
        
        # Statistics and info panel (bottom row, spans all columns)
        self.axes['stats'] = self.fig.add_subplot(gs[2, :])
        self.axes['stats'].axis('off')
        
        # Calculate layout for the graph
        self.calculate_graph_layout()
        
        plt.tight_layout()
        plt.subplots_adjust(top=0.92, hspace=0.3, wspace=0.3)
        
    def calculate_graph_layout(self):
        """Calculate an improved layout for the graph visualization"""
        # Get graph information
        nodes = list(self.G.nodes())
        
        # Check if this is a path-like graph or has a start and end node
        if len(nodes) > 0:
            start_node = nodes[0]
            end_node = nodes[-1]
            
            # Try to detect the type of graph based on connectivity
            in_degree = {n: self.G.in_degree(n) for n in self.G.nodes()}
            out_degree = {n: self.G.out_degree(n) for n in self.G.nodes()}
            
            # Identify potential start (0 in-degree) and end nodes (0 out-degree)
            potential_starts = [n for n, d in in_degree.items() if d == 0]
            potential_ends = [n for n, d in out_degree.items() if d == 0]
            
            if potential_starts and not potential_ends:
                # This is likely a DAG with clear start but no clear end
                layout_type = "layered"
            elif potential_starts and potential_ends:
                # This is likely a DAG with clear start and end
                layout_type = "layered"
            else:
                # This is a general graph, possibly with cycles
                layout_type = "general"
                
            # Implement different layout strategies based on graph type
            if layout_type == "layered":
                self.pos = self.create_layered_layout(start_node)
            else:
                # Use a force-directed layout with lots of iterations for better separation
                self.pos = nx.spring_layout(self.G, seed=42, iterations=500, k=1.5/np.sqrt(self.G.number_of_nodes()))
                
            # Make sure nodes are not too close to the edge
            self.ensure_node_margin()
        else:
            # Fallback to standard spring layout for empty or very small graphs
            self.pos = nx.spring_layout(self.G, seed=42)
    
    def create_layered_layout(self, start_node):
        """Create a layered layout for directed graphs, with nodes arranged in layers by path distance"""
        pos = {}
        
        # Compute shortest path lengths from start node
        lengths = nx.single_source_shortest_path_length(self.G, start_node)
        
        # Group nodes by their distance from start node
        layers = {}
        for node, length in lengths.items():
            if length not in layers:
                layers[length] = []
            layers[length].append(node)
        
        # Add any nodes not reachable from start node to the last layer
        max_layer = max(layers.keys()) if layers else 0
        for node in self.G.nodes():
            if node not in lengths:
                if max_layer + 1 not in layers:
                    layers[max_layer + 1] = []
                layers[max_layer + 1].append(node)
        
        # Calculate positions layer by layer
        max_layer = max(layers.keys())
        for layer, nodes in layers.items():
            y = 1.0 - layer / max(1, max_layer)  # Normalize y position
            
            # Spread nodes horizontally
            total_nodes = len(nodes)
            for i, node in enumerate(nodes):
                x = (i + 0.5) / max(1, total_nodes)
                pos[node] = np.array([x, y])
        
        return pos
    
    def ensure_node_margin(self, margin=0.05):
        """Ensure that nodes are not too close to the edge of the drawing area"""
        if not self.pos:
            return
            
        # Find the current bounds
        x_min = min(pos[0] for pos in self.pos.values())
        x_max = max(pos[0] for pos in self.pos.values())
        y_min = min(pos[1] for pos in self.pos.values())
        y_max = max(pos[1] for pos in self.pos.values())
        
        # Calculate scaling factors to ensure margins
        x_scale = (1.0 - 2 * margin) / max(0.001, x_max - x_min)
        y_scale = (1.0 - 2 * margin) / max(0.001, y_max - y_min)
        
        # Apply scaling and shifting to all positions
        for node in self.pos:
            x, y = self.pos[node]
            x_new = margin + (x - x_min) * x_scale
            y_new = margin + (y - y_min) * y_scale
            self.pos[node] = np.array([x_new, y_new])
        
    def draw_graph(self):
        """Draw the graph with nodes and edges"""
        ax = self.axes['graph']
        ax.clear()
        
        # Make sure the axis limits are set explicitly for better control
        ax.set_xlim(-0.1, 1.1)
        ax.set_ylim(-0.1, 1.1)
        
        # Calculate edge curvature for better visualization of parallel edges
        edge_curvatures = self.calculate_edge_curvatures()
        
        # Draw edges with different colors and curvatures
        for i, (u, v, data) in enumerate(self.G.edges(data=True)):
            if self.current_best_path and u in self.current_best_path and v in self.current_best_path:
                # Check if this edge is in the best path
                u_idx = self.current_best_path.index(u)
                if u_idx < len(self.current_best_path) - 1 and self.current_best_path[u_idx + 1] == v:
                    edge_color = 'red'
                    edge_width = 3
                    alpha = 1.0
                else:
                    edge_color = 'gray'
                    edge_width = 1
                    alpha = 0.5
            else:
                edge_color = 'gray'
                edge_width = 1
                alpha = 0.5
                
            # Draw the edge
            self.draw_curved_edge(ax, u, v, edge_curvatures.get((u, v), 0), 
                                 color=edge_color, width=edge_width, alpha=alpha)
            
        # Draw edge labels for weights
        edge_labels = {(u, v): d["weight"] for u, v, d in self.G.edges(data=True)}
        nx.draw_networkx_edge_labels(self.G, self.pos, edge_labels=edge_labels, 
                                   ax=ax, font_size=8, font_color='black',
                                   bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2))
        
        # Draw all nodes with default styling
        nx.draw_networkx_nodes(self.G, self.pos, node_size=500, node_color="lightblue", 
                              ax=ax, edgecolors='black', linewidths=1.5)
        
        # Highlight nodes in the best path if available
        if self.current_best_path:
            # Highlight nodes in the best path
            nx.draw_networkx_nodes(self.G, self.pos, nodelist=self.current_best_path, 
                                  node_size=500, node_color="lightgreen", 
                                  ax=ax, edgecolors='darkgreen', linewidths=2)
            
            # Draw a special marker for start and end nodes
            if len(self.current_best_path) > 0:
                start_node = self.current_best_path[0]
                nx.draw_networkx_nodes(self.G, self.pos, nodelist=[start_node], 
                                     node_size=600, node_color="lime", 
                                     ax=ax, edgecolors='darkgreen', linewidths=2.5)
                                     
                end_node = self.current_best_path[-1]
                nx.draw_networkx_nodes(self.G, self.pos, nodelist=[end_node], 
                                     node_size=600, node_color="gold", 
                                     ax=ax, edgecolors='darkgoldenrod', linewidths=2.5)
        
        # Draw node labels with better visibility
        nx.draw_networkx_labels(self.G, self.pos, ax=ax, font_size=10, font_weight='bold',
                              font_color='black', bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=2))
        
        # Add iteration text
        ax.text(0.02, 0.98, f"Iteration: {self.current_iteration}/{self.max_iterations}", 
                transform=ax.transAxes, fontsize=12, fontweight='bold',
                verticalalignment='top', bbox=dict(facecolor='white', alpha=0.7))
        
        # Add fitness text
        fitness_value = self.fitness_data[-1] if self.fitness_data else 0
        ax.text(0.02, 0.92, f"Best Fitness: {fitness_value:.2f}", 
                transform=ax.transAxes, fontsize=12, fontweight='bold',
                verticalalignment='top', bbox=dict(facecolor='white', alpha=0.7))
                
        # Add a legend
        legend_elements = [
            mpatches.Patch(facecolor='lightblue', edgecolor='black', label='Regular Node'),
            mpatches.Patch(facecolor='lightgreen', edgecolor='darkgreen', label='Path Node'),
            mpatches.Patch(facecolor='lime', edgecolor='darkgreen', label='Start Node'),
            mpatches.Patch(facecolor='gold', edgecolor='darkgoldenrod', label='End Node'),
            mpatches.Patch(facecolor='red', label='Best Path'),
        ]
        ax.legend(handles=legend_elements, loc='lower right')
        
        # Remove axis
        ax.set_axis_off()
    
    def calculate_edge_curvatures(self):
        """Calculate appropriate curvature parameters for edges to avoid overlap"""
        curvatures = {}
        
        # Identify parallel edges (edges between the same pair of nodes)
        edge_count = {}
        for u, v in self.G.edges():
            if (u, v) in edge_count:
                edge_count[(u, v)] += 1
            else:
                edge_count[(u, v)] = 1
                
            # Check for reverse edge
            if (v, u) in edge_count:
                edge_count[(v, u)] += 1
                
        # Assign curvature based on edge count
        for (u, v), count in edge_count.items():
            if count > 1 or (v, u) in edge_count:
                # For parallel or bidirectional edges, use curved arrows
                curvatures[(u, v)] = 0.2
                if (v, u) in edge_count:
                    curvatures[(v, u)] = -0.2
            else:
                # For single edges, use straight arrows
                curvatures[(u, v)] = 0
                
        return curvatures
                
    def draw_curved_edge(self, ax, node1, node2, rad, color='gray', width=1, alpha=0.5):
        """Draw a curved edge between two nodes"""
        pos1 = self.pos[node1]
        pos2 = self.pos[node2]
        
        # Define the arrow style
        arrow_style = mpatches.ArrowStyle.Fancy(head_length=10, head_width=8, tail_width=0.2)
        
        # Create a curved arrow connection
        arrow = mpatches.FancyArrowPatch(
            pos1, pos2, 
            connectionstyle=f'arc3,rad={rad}',
            arrowstyle=arrow_style,
            color=color, 
            linewidth=width,
            alpha=alpha,
            zorder=0  # Make sure edges are drawn below nodes
        )
        
        # Add the arrow to the axis
        ax.add_patch(arrow)
    
    def update_convergence_plot(self):
        """Update the convergence plot with current data"""
        ax = self.axes['convergence']
        ax.clear()
        ax.set_title("Fitness Convergence", fontweight='bold')
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Fitness Value")
        
        if self.iteration_data and self.fitness_data:
            # Plot best fitness
            ax.plot(self.iteration_data, self.fitness_data, 'r-', marker='o', markersize=3, label='Best Fitness')
            
            # Plot average fitness if available
            if self.avg_fitness_data:
                ax.plot(self.iteration_data, self.avg_fitness_data, 'b-', alpha=0.7, label='Avg Fitness')
            
            # Plot min fitness if available
            if self.min_fitness_data:
                ax.plot(self.iteration_data, self.min_fitness_data, 'g-', alpha=0.5, label='Min Fitness')
            
            ax.legend(loc='lower right')
            
        ax.grid(True)
    
    def update_distribution_plot(self):
        """Update the nest distribution plot"""
        ax = self.axes['distribution']
        ax.clear()
        ax.set_title("Fitness Distribution of Nests", fontweight='bold')
        ax.set_xlabel("Nest Index")
        ax.set_ylabel("Fitness Value")
        
        if hasattr(self.csa, 'nests') and self.csa.nests:
            # Extract fitness values for all nests
            fitness_values = [nest.fitness for nest in self.csa.nests]
            indices = list(range(len(fitness_values)))
            
            # Color bars based on whether they would be abandoned
            colors = ['green'] * len(fitness_values)
            num_to_abandon = int(self.num_nests * self.pa)
            for i in range(max(0, len(fitness_values) - num_to_abandon), len(fitness_values)):
                colors[i] = 'red'
                
            ax.bar(indices, fitness_values, color=colors, alpha=0.7)
            
            # Add horizontal line for average
            avg_fitness = sum(fitness_values) / len(fitness_values)
            ax.axhline(y=avg_fitness, color='blue', linestyle='--', label=f'Avg: {avg_fitness:.2f}')
            
            # Add legend for abandoned nests
            red_patch = mpatches.Patch(color='red', alpha=0.7, label='Likely to be abandoned')
            green_patch = mpatches.Patch(color='green', alpha=0.7, label='Likely to be kept')
            ax.legend(handles=[red_patch, green_patch], loc='upper right')
        
        ax.grid(True)
    
    def update_path_length_plot(self):
        """Update the path length plot"""
        ax = self.axes['path_length']
        ax.clear()
        ax.set_title("Path Length History", fontweight='bold')
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best Path Length")
        
        if self.iteration_data and self.path_lengths:
            ax.plot(self.iteration_data, self.path_lengths, 'purple', marker='o', markersize=3)
            
            # Add annotations for significant changes
            for i in range(1, len(self.path_lengths)):
                if i > 1 and self.path_lengths[i] != self.path_lengths[i-1]:
                    ax.annotate(f"{self.path_lengths[i]}", 
                                xy=(self.iteration_data[i], self.path_lengths[i]),
                                xytext=(5, 0), textcoords='offset points',
                                fontsize=8)
        
        ax.grid(True)
    
    def update_progress_bar(self):
        """Update the progress bar"""
        ax = self.axes['progress']
        ax.clear()
        ax.set_title("Optimization Progress", fontweight='bold')
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Progress (%)")
        ax.get_yaxis().set_visible(False)
        
        # Calculate progress percentage
        progress = (self.current_iteration / self.max_iterations) * 100
        
        # Draw progress bar
        ax.barh(0.5, progress, height=0.5, color='green', alpha=0.6)
        ax.barh(0.5, 100, height=0.5, color='gray', alpha=0.3)
        
        # Add percentage text
        ax.text(50, 0.5, f"{progress:.1f}%", 
                ha='center', va='center', fontsize=12, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.7))
    
    def update_stats_panel(self):
        """Update statistics and information panel"""
        ax = self.axes['stats']
        ax.clear()
        ax.axis('off')
        
        # Create a box for the stats
        rect = plt.Rectangle((0.01, 0.01), 0.98, 0.98, fill=True, alpha=0.1, 
                            color='gray', transform=ax.transAxes)
        ax.add_patch(rect)
        
        # Basic algorithm info
        info_text = [
            f"Algorithm: Cuckoo Search with Lévy Flights",
            f"Parameters: Nests={self.num_nests}, Beta={self.beta}, Pa={self.pa}",
        ]
        
        # Current stats
        current_stats = []
        if hasattr(self.csa, 'nests') and self.csa.nests:
            fitness_values = [nest.fitness for nest in self.csa.nests]
            current_stats = [
                f"Current Best Fitness: {max(fitness_values):.2f}",
                f"Average Fitness: {sum(fitness_values)/len(fitness_values):.2f}",
                f"Fitness Variance: {np.var(fitness_values):.2f}",
                f"Best Path Length: {len(self.current_best_path) if self.current_best_path else 0}",
            ]
        
        # Abandonment stats
        abandonment_stats = [
            f"Abandoned Nests (This Iteration): {self.newly_abandoned}",
            f"Total Abandoned Nests: {self.total_abandoned}",
            f"Abandonment Rate: {self.pa * 100:.1f}%",
        ]
        
        # Path info
        path_info = []
        if self.current_best_path:
            path_str = " → ".join(map(str, self.current_best_path))
            path_cost = sum(self.G[self.current_best_path[i]][self.current_best_path[i+1]]['weight'] 
                           for i in range(len(self.current_best_path)-1)
                           if self.G.has_edge(self.current_best_path[i], self.current_best_path[i+1]))
            path_info = [
                f"Best Path: {path_str}",
                f"Path Cost: {path_cost:.2f}",
            ]
        
        # Combine all text sections
        all_text = []
        all_text.append("\n".join(info_text))
        all_text.append("\n".join(current_stats))
        all_text.append("\n".join(abandonment_stats))
        all_text.append("\n".join(path_info))
        
        # Position the text sections
        positions = [(0.02, 0.8), (0.02, 0.5), (0.5, 0.8), (0.5, 0.5)]
        
        for i, (text, pos) in enumerate(zip(all_text, positions)):
            ax.text(pos[0], pos[1], text, transform=ax.transAxes,
                    verticalalignment='top', fontsize=10,
                    bbox=dict(facecolor='white', alpha=0.7))
    
    def animation_step(self, i):
        """Animation update function for each step"""
        if i < self.max_iterations:
            self.current_iteration = i + 1
            
            # Track how many nests are going to be abandoned
            prev_nests = [nest.path for nest in self.csa.nests] if hasattr(self.csa, 'nests') else []
            
            # Perform one iteration of the algorithm
            self.csa.iterate_once(i)
            
            # Get the current best nest
            best_fitness = self.csa.best_nest.fitness
            best_path = self.csa.best_nest.path
            
            # Calculate how many nests were abandoned
            current_nests = [nest.path for nest in self.csa.nests]
            self.newly_abandoned = sum(1 for p in prev_nests if p not in current_nests)
            self.total_abandoned += self.newly_abandoned
            
            # Get the valid path up to the last node
            last_node = list(self.G.nodes)[-1]
            try:
                last_node_index = best_path.index(last_node) + 1
                self.current_best_path = best_path[:last_node_index]
            except ValueError:
                # If the last node is not in the path, use the whole path
                self.current_best_path = best_path
            
            # Update data for plotting
            self.iteration_data.append(i)
            self.fitness_data.append(best_fitness)
            self.path_lengths.append(len(self.current_best_path))
            
            # Calculate and store average and min fitness
            if hasattr(self.csa, 'nests') and self.csa.nests:
                fitness_values = [nest.fitness for nest in self.csa.nests]
                self.avg_fitness_data.append(sum(fitness_values) / len(fitness_values))
                self.min_fitness_data.append(min(fitness_values))
            
            # Update all visualization components
            self.draw_graph()
            self.update_convergence_plot()
            self.update_distribution_plot()
            self.update_path_length_plot()
            self.update_progress_bar()
            self.update_stats_panel()
            
            return tuple(self.axes.values())
        
        return tuple(self.axes.values())

    def save_figure(self, filename='cuckoo_visualization.png'):
        """Save the current figure to a file"""
        self.fig.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {os.path.abspath(filename)}")
    
    def run_visualization(self, save=False, filename='cuckoo_visualization.png'):
        """Run the visualization animation"""
        self.initialize_visualization()
        
        # Initialize the cuckoo search algorithm
        self.csa = CuckooSearchWithVis(self.G, self.num_nests, self.max_iterations, self.beta, self.pa)
        
        # Create animation
        self.ani = animation.FuncAnimation(
            self.fig, self.animation_step, frames=self.max_iterations,
            interval=self.interval, blit=False, repeat=False
        )
        
        plt.tight_layout()
        
        if save:
            # Save the animation as a video file if possible, otherwise save last frame
            try:
                Writer = animation.writers['ffmpeg']
                writer = Writer(fps=15, metadata=dict(artist='CuckooSearch'), bitrate=1800)
                movie_file = os.path.splitext(filename)[0] + '.mp4'
                self.ani.save(movie_file, writer=writer)
                print(f"Saved animation to {os.path.abspath(movie_file)}")
            except Exception as e:
                print(f"Could not save animation: {e}")
                print("Saving final state as image instead.")
                # Run the algorithm to completion
                for i in range(self.max_iterations):
                    self.animation_step(i)
                # Save the final state
                self.save_figure(filename)
        else:
            plt.show()
        
    def run_static_visualization(self, save=False, filename='cuckoo_visualization.png'):
        """Run the algorithm once and show the final result as a static visualization"""
        self.initialize_visualization()
        
        # Initialize and run the cuckoo search algorithm
        self.csa = CuckooSearch(self.G, self.num_nests, self.max_iterations, self.beta, self.pa)
        best_path, best_fitness = self.csa.optimize()
        
        # Update the current best path
        self.current_best_path = best_path
        self.current_iteration = self.max_iterations
        
        # Extract iteration data
        for i, data_point in enumerate(self.csa.test_results):
            self.iteration_data.append(data_point[0])
            self.fitness_data.append(data_point[1])
            self.path_lengths.append(len(best_path))
            
            # Generate reasonable values for visualization completeness
            if hasattr(self.csa, 'nests') and self.csa.nests:
                fitness_values = [nest.fitness for nest in self.csa.nests]
                self.avg_fitness_data.append(sum(fitness_values) / len(fitness_values))
                self.min_fitness_data.append(min(fitness_values))
            else:
                # Mock data if real data is unavailable
                self.avg_fitness_data.append(data_point[1] * 0.8)
                self.min_fitness_data.append(data_point[1] * 0.6)
        
        # Update all visualization components
        self.draw_graph()
        self.update_convergence_plot()
        self.update_distribution_plot()
        self.update_path_length_plot()
        self.update_progress_bar()
        self.update_stats_panel()
        
        plt.tight_layout()
        
        if save:
            self.save_figure(filename)
        else:
            plt.show()


class CuckooSearchWithVis(CuckooSearch):
    """Extended CuckooSearch class with step-by-step iteration capability for visualization"""
    
    def iterate_once(self, iteration):
        """Perform a single iteration of the Cuckoo Search algorithm"""
        # Get a cuckoo by random walk (Lévy flight)
        i = random.randint(0, self.num_nests - 1)
        nest_i = self.nests[i]
        new_nest = self.get_cuckoo_by_levy_flight(nest_i)
        
        # Choose a random nest to compare
        j = random.randint(0, self.num_nests - 1)
        while j == i:
            j = random.randint(0, self.num_nests - 1)
        nest_j = self.nests[j]
        
        # Replace j with new solution if better
        if new_nest.fitness > nest_j.fitness:
            self.nests[j] = new_nest
            self.test_cases += 1
        
        # Abandon worst nests and build new ones
        self.abandon_worst_nests()
        
        # Find current best
        current_best = self.get_best_nest()
        
        # Update best solution found so far
        if self.best_nest is None or current_best.fitness > self.best_nest.fitness:
            self.best_nest = current_best
        
        # Record progress
        self.test_results.append([iteration, self.best_nest.fitness, self.test_cases])
        
        return self.best_nest.path, self.best_nest.fitness


if __name__ == "__main__":
    # Create a sample graph
    Gn = nx.DiGraph()
    
    # Add nodes to the graph
    for i in range(11):
        Gn.add_node(i)
        
    edges = [(0, 1,{'weight': 1}), (1, 3,{'weight': 2}), (1, 2,{'weight': 1}),(2, 4,{'weight': 2}),
            (3, 2,{'weight': 2}),(3, 4,{'weight': 1}),(3, 5,{'weight': 2}),(3, 7,{'weight': 4}),
            (4, 5,{'weight': 1}),(4, 6,{'weight': 2}),(5, 7,{'weight': 2}),(5, 8,{'weight': 3}),
            (6, 7,{'weight': 1}),(7, 9,{'weight': 2}),(8, 10,{'weight': 2}),(9, 10,{'weight': 1})]
    
    Gn.add_edges_from(edges)
    
    # Create and run the visualization
    vis = CuckooSearchVisualization(Gn, num_nests=25, max_iterations=50, beta=1.5, pa=0.25, interval=200)
    
    # Choose between animation or static visualization
    print("1. Run animated visualization")
    print("2. Run static visualization (faster)")
    print("3. Run and save static visualization")
    print("4. Run and save animation (requires ffmpeg)")
    
    choice = input("Choose an option (1/2/3/4): ")
    
    if choice == "1":
        vis.run_visualization()
    elif choice == "3":
        filename = input("Enter filename to save (default: cuckoo_viz.png): ") or "cuckoo_viz.png"
        vis.run_static_visualization(save=True, filename=filename)
    elif choice == "4":
        filename = input("Enter filename to save (default: cuckoo_animation.mp4): ") or "cuckoo_animation.mp4"
        vis.run_visualization(save=True, filename=filename) 
    else:
        vis.run_static_visualization() 