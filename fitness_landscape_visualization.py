import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import cm
from matplotlib.colors import Normalize
import random
import math
import os
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, Patch
class Nest:
    """Represents a nest in the Cuckoo Search algorithm on a 2D landscape"""
    def __init__(self, x, y, fitness_fn, bounds):
        self.x = x
        self.y = y
        self.fitness_fn = fitness_fn
        self.bounds = bounds
        self.fitness = self.calculate_fitness()
        self.history = [(x, y)]  # Track position history for visualization

    def calculate_fitness(self):
        """Calculate fitness based on the fitness function"""
        return self.fitness_fn(self.x, self.y)
    
    def update_position(self, x, y):
        """Update the position of the nest"""
        # Keep within bounds
        x = max(min(x, self.bounds[0][1]),self.bounds[0][0])
        y = max(min(y, self.bounds[1][1]), self.bounds[1][0])
        
        self.x=x
        self.y = y
        self.fitness= self.calculate_fitness()
        self.history.append((x, y))
    def copy(self):
        """Create a copy of this nest"""
        new_nest= Nest(self.x, self.y, self.fitness_fn, self.bounds)
        new_nest.fitness = self.fitness
        new_nest.history = self.history.copy()
        # Copy history for plotting

        return new_nest
class LandscapeCuckooSearch:
    """Implementation of Cuckoo Search on a 2D landscape I chose d=2"""
    def __init__(self, fitness_fn, bounds, num_nests=25, pa=0.25, beta=1.5):
        """
        Initialize Cuckoo Search algorithm
        Parameters:
        fitness_fn : function
             The fitness function to optimize (maximize)
        bounds : list of tuples
            Bounds for each dimension : min, max for each entered dimention
        num_nests : int
            Number of nests (solutions)
        pa : float
            Abandonment probability also discovery rate in nature ?
        beta : float
            Lévy flight parameter (usually between 1 and 3)
        """
        self.fitness_fn = fitness_fn
        self.bounds = bounds
        self.num_nests = num_nests
        self.pa = pa
        self.beta = beta
        # Initialize nests with random positions
        self.nests = self.initialize_nests()
        # Track the best nest found so far
        
        self.best_nest = max(self.nests, key=lambda n: n.fitness)
        # these metrics for visualization
        self.iteration = 0
        self.abandoned_nests = []
        self.new_nests = []
        self.current_levy_flight = None  
        self.selected_nest_idx = None
        self.comparison_nest_idx = None 
        self.levy_flight_nest = None
        self.levy_flight_accepted = None 
        
        # things for conversion plot
        self.iteration_history = []
        self.best_fitness_history = []
        self.avg_fitness_history = []
    def initialize_nests(self):
        """Initialize nests with random positions"""
        nests = []
        print("\nInitializing nests:")
        for i in range(self.num_nests):
            x = random.uniform(self.bounds[0][0], self.bounds[0][1])
            y = random.uniform(self.bounds[1][0], self.bounds[1][1])
            nest = Nest(x, y, self.fitness_fn, self.bounds)
            nests.append(nest)
            print(f"Nest {i}: Position=({x:.2f}, {y:.2f}), Fitness={nest.fitness:.2f}")
        return nests
    
    def levy_flight(self):
        """Generate a step using Lévy flight"""
        sigma = (math.gamma(1 + self.beta) * np.sin(np.pi * self.beta / 2) / 
                (math.gamma((1 + self.beta) / 2) * self.beta * 2**((self.beta - 1) / 2)))**(1 / self.beta)
        u = np.random.normal(0, sigma, 2) 
        v = np.random.normal(0, 1, 2)
        step = u / (abs(v)**(1 / self.beta))
        return step
    
    def get_cuckoo(self, i):
        """Generate a new solution for nest i via Lévy flights"""
        nest = self.nests[i]
        step = self.levy_flight()
        # Scale the step by a factor related to the bounds
        scale_factor = min((self.bounds[0][1] - self.bounds[0][0]), 
                            (self.bounds[1][1] - self.bounds[1][0])) * 0.05

        # New position
        new_x= nest.x +step[0]*scale_factor
        new_y= nest.y +step[1] * scale_factor
        
        # Create a new nest with the updated position
        new_nest = Nest(new_x, new_y, self.fitness_fn, self.bounds)
        # Record the current Lévy flight
        self.current_levy_flight = ((nest.x, nest.y), (new_nest.x, new_nest.y))
        self.selected_nest_idx = i
        
        print(f"\nLévy flight from nest {i}:")
        print(f"Start: ({nest.x:.2f}, {nest.y:.2f}), Fitness: {nest.fitness:.2f}")
        print(f"End: ({new_nest.x:.2f}, {new_nest.y:.2f}), Fitness: {new_nest.fitness:.2f}")
        return new_nest
    
    def abandon_worst_nests(self):
        """Abandon a fraction of worse nests and build new ones"""
        # Sort nests by fitness (descending)
        self.nests.sort(key=lambda x: x.fitness, reverse=True)
        
        # Keep track of the best nest
        self.best_nest = self.nests[0]
        
        print(f"\nBest nest: Position=({self.best_nest.x:.2f}, {self.best_nest.y:.2f}), Fitness={self.best_nest.fitness:.2f}")
        
        # Keep the best nests, replace the worst ones
        num_to_keep = int(self.num_nests * (1 - self.pa))
        
        # Record which nests are being abandoned
        self.abandoned_nests = self.nests[num_to_keep:]
        print(f"\nAbandoning {len(self.abandoned_nests)} worst nests:")
        for nest in self.abandoned_nests:
            print(f"Abandoned: Position=({nest.x:.2f}, {nest.y:.2f}), Fitness={nest.fitness:.2f}")
        
        # Keep the best nests
        best_nests = self.nests[:num_to_keep]
        
        # Generate new nests to replace the abandoned ones
        new_nests = []
        print("\nCreating new nests:")
        for i in range(self.num_nests - num_to_keep):
            x = random.uniform(self.bounds[0][0], self.bounds[0][1])
            y = random.uniform(self.bounds[1][0], self.bounds[1][1])
            new_nest = Nest(x, y, self.fitness_fn, self.bounds)
            new_nests.append(new_nest)
            print(f"New nest {i}: Position=({x:.2f}, {y:.2f}), Fitness={new_nest.fitness:.2f}")
        
        # Record which nests are new
        self.new_nests = new_nests
        
        # Combine the kept and new nests
        self.nests = best_nests + new_nests
    
    # def iterate_once(self):
    #     """Perform one iteration of the Cuckoo Search algorithm"""
    #     self.iteration += 1
    #     print(f"\n=== Iteration {self.iteration} ===")
        
    #     # Clear tracking lists
    #     self.abandoned_nests = []
    #     self.new_nests = []
    #     self.current_levy_flight = None
    #     self.selected_nest_idx = None
    #     self.comparison_nest_idx = None
    #     self.levy_flight_nest = None
    #     self.levy_flight_accepted = None
        
    #     # Get a cuckoo by Lévy flight
    #     i = random.randint(0, self.num_nests - 1)
    #     new_nest = self.get_cuckoo(i)
    #     self.levy_flight_nest = new_nest  # Track the potential new nest
        
    #     # Choose a random nest to compare
    #     j = random.randint(0, self.num_nests - 1)
    #     while j == i:
    #         j = random.randint(0, self.num_nests - 1)
    #     self.comparison_nest_idx = j  # Track which nest we're comparing with
        
    #     # Replace j with new solution if better
    #     if new_nest.fitness > self.nests[j].fitness:
    #         print(f"\nReplacing nest {j} (fitness={self.nests[j].fitness:.2f}) with new nest (fitness={new_nest.fitness:.2f})")
    #         self.nests[j] = new_nest
    #         self.levy_flight_accepted = True
    #     else:
    #         print(f"\nKeeping original nest {j} (better fitness={self.nests[j].fitness:.2f} vs {new_nest.fitness:.2f})")
    #         self.levy_flight_accepted = False
        
    #     # Abandon worst nests and build new ones
    #     self.abandon_worst_nests()
        
    #     # Update history for convergence plots
    #     self.iteration_history.append(self.iteration)
    #     self.best_fitness_history.append(self.best_nest.fitness)
    #     avg_fitness = sum(nest.fitness for nest in self.nests) / len(self.nests)
    #     self.avg_fitness_history.append(avg_fitness)
        
    #     return self.best_nest

class FitnessLandscapeVisualization:
    def __init__(self, 
                 fitness_fn, 
                 bounds, 
                 num_nests=25, 
                 max_iterations=50, 
                 beta=1.5, 
                 pa=0.25, 
                 interval=2000,
                 step_delay=1.0,
                 function_name="Test Function"):
        """
        Initialize visualization
        Parameters:
        fitness_fn : function
            The fitness function to optimize (maximize)
        bounds : list of tuples
            Bounds for each dimension [(x_min, x_max), (y_min, y_max)]
        num_nests : int
            Number of nests (solutions)
        max_iterations : int
            Maximum number of iterations
        beta : float
            Lévy flight parameter
        pa : float
            Abandonment probability
        interval : int
            Animation interval in milliseconds between iterations
        step_delay : float
            Delay in seconds between steps within an iteration
        function_name : str
            Name of the test function
        """
        self.fitness_fn = fitness_fn
        self.bounds = bounds
        self.num_nests = num_nests
        self.max_iterations = max_iterations
        self.beta = beta
        self.pa = pa
        self.interval = interval
        self.step_delay = step_delay
        self.function_name = function_name
        # track which nests we're highlighting
        self.selected_nest_idx   = None
        self.comparison_nest_idx = None
        self.levy_flight_nest    = None
        self.levy_flight_accepted= None
        # Initialize algorithm
        self.cs = None
        
        # Initialize figure and axes
        self.fig = None
        self.axes = {}
        
        # Animation state
        self.animation_state = 0  # Track sub-steps within iteration
        self.current_iteration = 0
        
    def initialize_visualization(self):
        """Set up the visualization layout"""
        plt.style.use('dark_background')
        self.fig = plt.figure(figsize=(20, 10))
        self.fig.suptitle(f"Cuckoo Search on {self.function_name} Landscape", 
                         fontsize=16, fontweight='bold')
        
        # Create grid layout
        gs = GridSpec(2, 3, figure=self.fig, width_ratios=[1.5, 0.85, 0.85])
        
        # Landscape view (left column, spans both rows)
        self.axes['landscape'] = self.fig.add_subplot(gs[:, 0])
        self.axes['landscape'].set_title("Fitness Landscape", fontweight='bold')
        self.axes['landscape'].set_xlabel("x")
        self.axes['landscape'].set_ylabel("y")
        
        # Convergence plot (top right)
        self.axes['convergence'] = self.fig.add_subplot(gs[0, 1])
        self.axes['convergence'].set_title("Fitness Convergence", fontweight='bold')
        self.axes['convergence'].set_xlabel("Iteration")
        self.axes['convergence'].set_ylabel("Fitness")
        self.axes['convergence'].grid(True, alpha=0.3)
        
        # Distribution plot (middle right)
        self.axes['distribution'] = self.fig.add_subplot(gs[1, 1])
        self.axes['distribution'].set_title("Nest Fitness Distribution", fontweight='bold')
        self.axes['distribution'].set_xlabel("Nest Index")
        self.axes['distribution'].set_ylabel("Fitness")
        self.axes['distribution'].grid(True, alpha=0.3)
        
        # 3D surface plot (right column)
        self.axes['surface'] = self.fig.add_subplot(gs[:, 2], projection='3d')
        self.axes['surface'].set_title("3D Fitness Landscape", fontweight='bold')
        self.axes['surface'].set_xlabel("x")
        self.axes['surface'].set_ylabel("y")
        self.axes['surface'].set_zlabel("Fitness")
        
        # Adjust layout
        plt.tight_layout()
        plt.subplots_adjust(top=0.92, right=0.95, wspace=0.3, hspace=0.3)
        
        # Draw initial landscape
        self.draw_fitness_landscape()
        
        # Initialize the algorithm
        self.cs = LandscapeCuckooSearch(
            self.fitness_fn, 
            self.bounds, 
            self.num_nests, 
            self.pa, 
            self.beta
        )
        # --- seed convergence history so the plot isn't empty ---
        initial_avg = sum(n.fitness for n in self.cs.nests) / len(self.cs.nests)
        self.cs.iteration_history    = [0]
        self.cs.best_fitness_history = [self.cs.best_nest.fitness]
        self.cs.avg_fitness_history  = [initial_avg]
        self.update_convergence_plot(self.axes['convergence'])

        
        # Add speed control buttons
        self.create_speed_controls()
        
    def draw_fitness_landscape(self):
        """Draw the fitness landscape as a contour plot and 3D surface"""
        # Create a grid of points
        x = np.linspace(self.bounds[0][0], self.bounds[0][1], 100)
        y = np.linspace(self.bounds[1][0], self.bounds[1][1], 100)
        X, Y = np.meshgrid(x, y)
        Z = np.zeros_like(X)
        
        # Calculate fitness values
        for i in range(X.shape[0]):
            for j in range(X.shape[1]):
                Z[i, j] = self.fitness_fn(X[i, j], Y[i, j])
        
        # Draw contour plot
        ax = self.axes['landscape']
        contour = ax.contourf(X, Y, Z, 50, cmap='viridis', alpha=0.7)
        self.fig.colorbar(contour, ax=ax, label='Fitness')
        
        # Draw 3D surface
        ax3d = self.axes['surface']
        surf = ax3d.plot_surface(X, Y, Z, cmap='viridis', alpha=0.8, 
                                rstride=2, cstride=2, edgecolor='none')
        
        # Set consistent z-axis limits
        zmin, zmax = np.min(Z), np.max(Z)
        margin = (zmax - zmin) * 0.1
        ax3d.set_zlim(zmin - margin, zmax + margin)
    
    def create_legend(self, ax):
        """Create a custom legend for the landscape plot"""
        # Define legend items with symbols manually drawn
        legend_elements = [
            Patch(facecolor='cyan', edgecolor='white', label='Current Nests'),
            Patch(facecolor='yellow', edgecolor='white', label='Source Nest'),
            Patch(facecolor='orange', edgecolor='white', label='Comparison Nest'),
            Patch(facecolor='magenta', edgecolor='white', label='Potential Nest'),
            Patch(facecolor='lime', edgecolor='white', label='Accepted/New Nest'),
            Patch(facecolor='red', edgecolor='white', label='Rejected Nest'),
            Patch(facecolor='gray', edgecolor='white', label='Abandoned Nest'),
            Patch(facecolor='yellow', edgecolor='red', label='Best Nest'),
            Patch(facecolor='white', edgecolor='white', label='Lévy Flight')
        ]
        
        # Add the legend directly
        ax.legend(handles=legend_elements, loc='upper right', fontsize=10,
                 framealpha=0.7, fancybox=True)
    
    def update_landscape_view(self, ax):
        ax.clear()
        # draw contour background
        x = np.linspace(self.bounds[0][0], self.bounds[0][1], 100)
        y = np.linspace(self.bounds[1][0], self.bounds[1][1], 100)
        X, Y = np.meshgrid(x, y)
        Z = np.vectorize(self.fitness_fn)(X, Y)
        ax.contourf(X, Y, Z, 50, cmap='viridis', alpha=0.7)

        # abandoned nests (gray X)
        if self.cs.abandoned_nests:
            ax.scatter(
                [n.x for n in self.cs.abandoned_nests],
                [n.y for n in self.cs.abandoned_nests],
                c='gray', marker='x', s=60, alpha=0.6, label='Abandoned'
            )

        # current (surviving) nests (cyan)
        CX = [n.x for n in self.cs.nests]
        CY = [n.y for n in self.cs.nests]
        ax.scatter(CX, CY, c='cyan', s=60, edgecolor='white', label='Current')

        # new nests (green)
        if self.cs.new_nests:
            NX = [n.x for n in self.cs.new_nests]
            NY = [n.y for n in self.cs.new_nests]
            ax.scatter(
                NX, NY,
                c='lime', s=100, marker='o',
                edgecolor='black', label='New'
            )

        # source nest (yellow)
        if self.selected_nest_idx is not None:
            sx, sy = CX[self.selected_nest_idx], CY[self.selected_nest_idx]
            ax.scatter([sx], [sy], c='yellow', s=120, edgecolor='black', label='Source')

        # comparison nest (orange)
        if self.comparison_nest_idx is not None:
            ox, oy = CX[self.comparison_nest_idx], CY[self.comparison_nest_idx]
            ax.scatter([ox], [oy], c='orange', s=120, edgecolor='black', label='Comparison')

        # Levy flight arrow
        if self.cs.current_levy_flight:
            (x1, y1), (x2, y2) = self.cs.current_levy_flight
            ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                        arrowstyle='->', color='white', lw=2))

        # potential nest (magenta) before accept/reject
        if self.levy_flight_nest is not None and self.levy_flight_accepted is None:
            ax.scatter(
                [self.levy_flight_nest.x],
                [self.levy_flight_nest.y],
                c='magenta', s=120, marker='P',
                edgecolor='black', label='Potential'
            )

        # best nest (star)
        bx, by = self.cs.best_nest.x, self.cs.best_nest.y
        ax.scatter([bx], [by], c='yellow', marker='*', s=200,
                edgecolor='red', lw=2, label='Best')

        # annotations
        ax.text(0.02, 0.98, f"Iter {self.current_iteration}/{self.max_iterations}",
                transform=ax.transAxes, color='white', va='top',
                bbox=dict(fc='black', alpha=0.6))
        ax.text(0.02, 0.93, f"Best Fit {self.cs.best_nest.fitness:.4f}",
                transform=ax.transAxes, color='white', va='top',
                bbox=dict(fc='black', alpha=0.6))

        ax.set_xlim(self.bounds[0])
        ax.set_ylim(self.bounds[1])
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.legend(loc='upper right', fontsize=8, framealpha=0.7)

    def update_3d_view(self):
        """Update the 3D surface plot with nest positions"""
        ax = self.axes['surface']
        
        # Clear only the scatter points, not the surface
        for collection in ax.collections:
            if isinstance(collection, plt.cm.ScalarMappable):
                continue  # Skip the surface plot
            collection.remove()
        
        # Plot current nests on the 3D surface
        for nest in self.cs.nests:
            z_val = nest.fitness
            ax.scatter([nest.x], [nest.y], [z_val], color='cyan', s=50, 
                      edgecolor='white')
        
        # Highlight the best nest
        best_z = self.cs.best_nest.fitness
        ax.scatter([self.cs.best_nest.x], [self.cs.best_nest.y], [best_z], 
                  color='yellow', s=100, marker='*', edgecolor='red', linewidth=2)
        
        ax.set_title("3D Fitness Landscape", fontweight='bold')
    
    def update_convergence_plot(self, ax):
        ax.clear()
        it = self.cs.iteration_history
        bf = self.cs.best_fitness_history
        af = self.cs.avg_fitness_history

        if it:
            ax.plot(it, bf,
                    color='yellow', marker='*', ms=8, lw=2,
                    label='Best Fit')
            ax.plot(it, af,
                    color='cyan', linestyle='--', marker='o',
                    ms=5, lw=1.5, alpha=0.8,
                    label='Avg Fit')

            ax.set_xlim(0, self.max_iterations)
            y_min = min(min(bf), min(af))
            y_max = max(max(bf), max(af))
            margin = (y_max - y_min) * 0.05
            ax.set_ylim(y_min - margin, y_max + margin)

        ax.set_title("Fitness Convergence")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Fitness")
        ax.grid(alpha=0.3)
        ax.legend(loc='lower right', framealpha=0.7)

    def update_distribution_plot(self, ax):
        """Update the nest distribution plot"""
        ax.clear()
        
        if not self.cs.nests:
            return
            
        # Get fitness values and sort them
        fitness_values = [nest.fitness for nest in self.cs.nests]
        # Create indices list at the beginning
        indices = list(range(len(fitness_values)))
        sorted_indices = np.argsort(fitness_values)[::-1]  # Descending order
        
        # Color bars based on whether they would be abandoned
        colors = ['cyan'] * len(fitness_values)
        num_to_abandon = int(self.num_nests * self.pa)
        for i in range(max(0, len(sorted_indices) - num_to_abandon), len(sorted_indices)):
            idx = sorted_indices[i]
            colors[idx] = 'gray'
            
        # Also mark new nests
        for i, nest in enumerate(self.cs.nests):
            if nest in self.cs.new_nests:
                colors[i] = 'lime'
                
        # Highlight source nest (if selected)
        if self.cs.selected_nest_idx is not None:
            colors[self.cs.selected_nest_idx] = 'yellow'
            
        # Highlight comparison nest (if selected)
        if self.cs.comparison_nest_idx is not None:
            colors[self.cs.comparison_nest_idx] = 'orange'
            
        # Highlight potential nest from Lévy flight
        if self.cs.levy_flight_accepted is not None:
            if self.cs.levy_flight_accepted:
                # If accepted, the nest is already in the nest list at comparison_nest_idx
                pass
            else:
                # If rejected, add it as a separate bar in a different color
                indices.append(len(indices))
                fitness_values.append(self.cs.levy_flight_nest.fitness)
                colors.append('red')  # Red for rejected nest
        elif self.cs.levy_flight_nest is not None and self.cs.comparison_nest_idx is None:
            # If we're in the state where we've generated a Lévy flight but not yet compared
            indices.append(len(indices))
            fitness_values.append(self.cs.levy_flight_nest.fitness)
            colors.append('magenta')  # Magenta for potential nest
        
        # Plot bars
        ax.bar(indices, fitness_values, color=colors, alpha=0.8)
        
        # Mark best nest
        best_idx = next((i for i, nest in enumerate(self.cs.nests) 
                       if nest is self.cs.best_nest), None)
        if best_idx is not None:
            ax.bar(best_idx, fitness_values[best_idx], color='yellow', alpha=0.8, edgecolor='red', linewidth=2)
        
        # Add horizontal line for average
        avg_fitness = sum(fitness_values[:len(self.cs.nests)]) / len(self.cs.nests)
        ax.axhline(y=avg_fitness, color='white', linestyle='--', alpha=0.7,
                  label=f'Avg: {avg_fitness:.4f}')
        
        # Add legend
        legend_elements = [
            Line2D([0], [0], color='cyan', lw=4, label='Kept Nests'),
            Line2D([0], [0], color='gray', lw=4, label='Abandoned Nests'),
            Line2D([0], [0], color='lime', lw=4, label='New Nests'),
            Line2D([0], [0], color='yellow', lw=4, label='Source Nest'),
            Line2D([0], [0], color='orange', lw=4, label='Comparison Nest'),
            Line2D([0], [0], color='magenta', lw=4, label='Potential Nest'),
            Line2D([0], [0], color='red', lw=4, label='Rejected Nest'),
            Line2D([0], [0], color='yellow', lw=4, label='Best Nest', markeredgecolor='red', markeredgewidth=2),
            Line2D([0], [0], color='white', linestyle='--', label='Average')
        ]
        ax.legend(handles=legend_elements, fontsize=8)
        
        ax.set_title("Nest Fitness Distribution", fontweight='bold')
        ax.set_xlabel("Nest Index")
        ax.set_ylabel("Fitness")
        ax.grid(True, alpha=0.3)
        
    def create_speed_controls(self):
        """Add speed control buttons to the figure"""
        # Add axes for the buttons
        speed_up_ax = self.fig.add_axes([0.92, 0.25, 0.07, 0.05])
        speed_down_ax = self.fig.add_axes([0.92, 0.18, 0.07, 0.05])
        pause_ax = self.fig.add_axes([0.92, 0.11, 0.07, 0.05])
        
        # Create buttons
        from matplotlib.widgets import Button
        speed_up = Button(speed_up_ax, 'Speed Up', color='lightblue', hovercolor='0.9')
        speed_down = Button(speed_down_ax, 'Slow Down', color='lightblue', hovercolor='0.9')
        pause_btn = Button(pause_ax, 'Pause/Play', color='salmon', hovercolor='0.9')
        
        # Connect callbacks
        speed_up.on_clicked(self.speed_up_callback)
        speed_down.on_clicked(self.speed_down_callback)
        pause_btn.on_clicked(self.pause_callback)
        
        # Store buttons as attributes
        self.speed_up_btn = speed_up
        self.speed_down_btn = speed_down
        self.pause_btn = pause_btn
        
        # Store initial state
        self.paused = False
        
    def speed_up_callback(self, event):
        """Callback for speeding up the animation"""
        self.interval = max(100, self.interval / 2)
        self.step_delay = max(0.1, self.step_delay / 2)
        self.ani.event_source.interval = self.interval
        print(f"Animation speed increased. Interval: {self.interval}ms, Step delay: {self.step_delay}s")
        
    def speed_down_callback(self, event):
        """Callback for slowing down the animation"""
        self.interval = min(10000, self.interval * 2)
        self.step_delay = min(5.0, self.step_delay * 2)
        self.ani.event_source.interval = self.interval
        print(f"Animation speed decreased. Interval: {self.interval}ms, Step delay: {self.step_delay}s")
        
    def pause_callback(self, event):
        """Callback for pausing/resuming the animation"""
        if self.paused:
            self.ani.event_source.start()
            self.paused = False
            print("Animation resumed")
        else:
            self.ani.event_source.stop()
            self.paused = True
            print("Animation paused")
    
    def animation_step(self, frame):
        """Advance the animation one sub‐step at a time."""
        # Stop if we’ve finished all iterations
        if self.current_iteration >= self.max_iterations:
            return tuple(self.axes.values())

        # STATE 0: just drawn last step, now do the Lévy flight
        if self.animation_state == 0:
            # pick a random nest to fly from
            idx = random.randint(0, self.num_nests - 1)
            self.selected_nest_idx = idx

            # perform and record flight
            new_n = self.cs.get_cuckoo(idx)
            self.levy_flight_nest = new_n
            self.levy_flight_accepted = None

            # draw
            self.update_landscape_view(self.axes['landscape'])
            self.animation_state = 1

        # STATE 1: highlight the comparison nest
        elif self.animation_state == 1:
            # pick a random host nest
            j = random.randint(0, self.num_nests - 1)
            while j == self.selected_nest_idx:
                j = random.randint(0, self.num_nests - 1)
            self.comparison_nest_idx = j

            # draw
            self.update_landscape_view(self.axes['landscape'])
            self.animation_state = 2

        # STATE 2: decide accept/reject
        elif self.animation_state == 2:
            old_fit = self.cs.nests[self.comparison_nest_idx].fitness
            new_fit = self.levy_flight_nest.fitness

            if new_fit > old_fit:
                # accept: replace host
                self.cs.nests[self.comparison_nest_idx] = self.levy_flight_nest.copy()
                self.levy_flight_accepted = True
            else:
                self.levy_flight_accepted = False

            # draw
            self.update_landscape_view(self.axes['landscape'])
            self.animation_state = 3

        # STATE 3: abandonment + convergence update
        else:
            # abandon worst nests
            self.cs.abandon_worst_nests()

            # update cs.iteration so histories use a real step count
            self.cs.iteration = self.current_iteration + 1
            self.cs.iteration_history.append(self.cs.iteration)
            self.cs.best_fitness_history.append(self.cs.best_nest.fitness)
            avg = sum(n.fitness for n in self.cs.nests) / len(self.cs.nests)
            self.cs.avg_fitness_history.append(avg)

            # redraw everything
            self.update_landscape_view(self.axes['landscape'])
            self.update_convergence_plot(self.axes['convergence'])
            self.update_distribution_plot(self.axes['distribution'])

            # advance counters
            self.current_iteration += 1
            self.animation_state = 0

        return tuple(self.axes.values())

    def update_all_views(self):
        """Update all visualization components"""
        self.update_landscape_view(self.axes['landscape'])
        self.update_3d_view()
        self.update_convergence_plot(self.axes['convergence'])
        self.update_distribution_plot(self.axes['distribution'])
        plt.pause(self.step_delay)  # Add delay between steps
    
    def run_visualization(self, save=False, filename='cuckoo_landscape.png'):
        """Run the visualization animation"""
        self.initialize_visualization()
        
        # Create animation
        self.ani = animation.FuncAnimation(
            self.fig, self.animation_step, 
            # Set a specific number of frames that guarantees all iterations complete
            frames=self.max_iterations * 5 + 10,  # 5 steps per iteration + buffer
            interval=self.interval, blit=False, repeat=False
        )
        
        # Add keyboard shortcuts for speed control
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        
        plt.tight_layout()
        
        if save:
            # Save the animation as a video file if possible, otherwise save last frame
            try:
                # Check file extension
                ext = os.path.splitext(filename)[1].lower()
                
                if ext == '.mp4':
                    # Video output
                    try:
                        Writer = animation.writers['ffmpeg']
                        writer = Writer(fps=15, metadata=dict(artist='CuckooSearch'), bitrate=1800)
                        self.ani.save(filename, writer=writer)
                        print(f"Saved animation to {os.path.abspath(filename)}")
                    except Exception as e:
                        print(f"Could not save animation: {e}")
                        print("Saving final state as image instead.")
                        # Change extension to png for image output
                        filename = os.path.splitext(filename)[0] + '.png'
                        # Run the algorithm to completion
                        for i in range(self.max_iterations * 5):  # 5 steps per iteration
                            self.animation_step(i)
                        # Save the final state
                        self.fig.savefig(filename, dpi=300, bbox_inches='tight')
                        print(f"Saved visualization to {os.path.abspath(filename)}")
                else:
                    # Image output - run to completion and save final frame
                    for i in range(self.max_iterations * 5):  # 5 steps per iteration
                        self.animation_step(i)
                    self.fig.savefig(filename, dpi=300, bbox_inches='tight')
                    print(f"Saved visualization to {os.path.abspath(filename)}")
            except Exception as e:
                print(f"Error saving output: {e}")
        else:
            print("Speed controls:")
            print("- '+' key or speed up button: Increase animation speed")
            print("- '-' key or slow down button: Decrease animation speed")
            print("- Space key or pause button: Pause/resume animation")
            plt.show()
            
    def on_key_press(self, event):
        """Handle keyboard shortcuts for speed control"""
        if event.key == '+':
            self.speed_up_callback(event)
        elif event.key == '-':
            self.speed_down_callback(event)
        elif event.key == ' ':
            self.pause_callback(event)

# Test functions for optimization

def rastrigin(x, y):
    """Rastrigin function (to be maximized, so we return negative)"""
    A = 10
    return -(A * 2 + (x**2 - A * np.cos(2 * np.pi * x)) + 
             (y**2 - A * np.cos(2 * np.pi * y)))

def ackley(x, y):
    """Ackley function (to be maximized, so we return negative)"""
    a, b, c = 20, 0.2, 2 * np.pi
    sum_sq = x**2 + y**2
    sum_cos = np.cos(c * x) + np.cos(c * y)
    term1 = -a * np.exp(-b * np.sqrt(sum_sq / 2))
    term2 = -np.exp(sum_cos / 2)
    return -(term1 + term2 + a + np.exp(1))

def himmelblau(x, y):
    """Himmelblau's function (to be maximized, so we return negative)"""
    return -((x**2 + y - 11)**2 + (x + y**2 - 7)**2)

def rosenbrock(x, y):
    """Rosenbrock function (to be maximized, so we return negative)"""
    a, b = 1, 100
    return -(b * (y - x**2)**2 + (a - x)**2)

if __name__ == "__main__":
    # Choose a test function
    print("Choose a test function:")
    print("1. Rastrigin function (multimodal, many local optima)")
    print("2. Ackley function (multimodal with flat outer region)")
    print("3. Himmelblau's function (4 identical local optima)")
    print("4. Rosenbrock function (narrow valley)")
    
    choice = input("Enter your choice (1-4): ")
    
    if choice == "2":
        func = ackley
        bounds = [(-5, 5), (-5, 5)]
        function_name = "Ackley Function"
    elif choice == "3":
        func = himmelblau
        bounds = [(-5, 5), (-5, 5)]
        function_name = "Himmelblau Function"
    elif choice == "4":
        func = rosenbrock
        bounds = [(-2, 2), (-1, 3)]
        function_name = "Rosenbrock Function"
    else:
        func = rastrigin
        bounds = [(-5.12, 5.12), (-5.12, 5.12)]
        function_name = "Rastrigin Function"
        
    # Create and run visualization
    vis = FitnessLandscapeVisualization(
        fitness_fn=func,
        bounds=bounds,
        num_nests=25,
        max_iterations=50,
        beta=1.5,
        pa=0.25,
        interval=2000,
        step_delay=1.0,
        function_name=function_name
    )
    
    save_option = input("Save animation? (y/n): ").lower().startswith('y')
    if save_option:
        filename = input("Enter filename (default: cuckoo_landscape.mp4): ") or "cuckoo_landscape.mp4"
        vis.run_visualization(save=True, filename=filename)
    else:
        vis.run_visualization() 