import argparse
import numpy as np
import time
from fitness_landscape_visualization import rastrigin, ackley, himmelblau, rosenbrock

class CuckooSearch:
    """Fast implementation of Cuckoo Search algorithm without visualization"""
    def __init__(self, fitness_fn, bounds, num_nests=25, pa=0.25, beta=1.5):
        """
        Initialize Cuckoo Search algorithm
        
        Parameters:
        -----------
        fitness_fn : function
            The fitness function to optimize (maximize)
        bounds : list of tuples
            Bounds for each dimension [(x_min, x_max), (y_min, y_max)]
        num_nests : int
            Number of nests (solutions)
        pa : float
            Abandonment probability (discovery rate)
        beta : float
            Lévy flight parameter (usually between 1 and 3)
        """
        self.fitness_fn = fitness_fn
        self.bounds = bounds
        self.num_nests = num_nests
        self.pa = pa
        self.beta = beta
        
        # Initialize nests
        self.nests = self.initialize_nests()
        
        # Track the best nest
        self.best_nest = self.get_best_nest()
        
        # Tracking for convergence data
        self.iteration_history = []
        self.best_fitness_history = []
        self.avg_fitness_history = []
        
    def initialize_nests(self):
        """Initialize nests with random positions"""
        nests = []
        for _ in range(self.num_nests):
            x = np.random.uniform(self.bounds[0][0], self.bounds[0][1])
            y = np.random.uniform(self.bounds[1][0], self.bounds[1][1])
            fitness = self.fitness_fn(x, y)
            nests.append((x, y, fitness))
        return nests
    
    def get_best_nest(self):
        """Get the nest with the best fitness"""
        return max(self.nests, key=lambda nest: nest[2])
    
    def levy_flight(self):
        """Generate a step using Lévy flight"""
        sigma = (np.math.gamma(1 + self.beta) * np.sin(np.pi * self.beta / 2) / 
                (np.math.gamma((1 + self.beta) / 2) * self.beta * 2**((self.beta - 1) / 2)))**(1 / self.beta)
        u = np.random.normal(0, sigma, 2)
        v = np.random.normal(0, 1, 2)
        step = u / (abs(v)**(1 / self.beta))
        return step
    
    def get_cuckoo(self, i):
        """Generate a new solution for nest i via Lévy flights"""
        x, y, _ = self.nests[i]
        step = self.levy_flight()
        
        # Scale the step by a factor related to the bounds
        scale_factor = min((self.bounds[0][1] - self.bounds[0][0]), 
                           (self.bounds[1][1] - self.bounds[1][0])) * 0.1
        
        # New position
        new_x = x + step[0] * scale_factor
        new_y = y + step[1] * scale_factor
        
        # Keep within bounds
        new_x = max(min(new_x, self.bounds[0][1]), self.bounds[0][0])
        new_y = max(min(new_y, self.bounds[1][1]), self.bounds[1][0])
        
        # Calculate fitness
        new_fitness = self.fitness_fn(new_x, new_y)
        
        return (new_x, new_y, new_fitness)
    
    def abandon_worst_nests(self):
        """Abandon a fraction of worse nests and build new ones"""
        # Sort nests by fitness (descending)
        self.nests.sort(key=lambda x: x[2], reverse=True)
        
        # Keep the best nests
        num_to_keep = int(self.num_nests * (1 - self.pa))
        best_nests = self.nests[:num_to_keep]
        
        # Generate new nests to replace the abandoned ones
        for _ in range(self.num_nests - num_to_keep):
            x = np.random.uniform(self.bounds[0][0], self.bounds[0][1])
            y = np.random.uniform(self.bounds[1][0], self.bounds[1][1])
            fitness = self.fitness_fn(x, y)
            best_nests.append((x, y, fitness))
        
        self.nests = best_nests
    
    def run(self, max_iterations=100, verbose=True):
        """Run the Cuckoo Search algorithm"""
        start_time = time.time()
        
        for iteration in range(1, max_iterations + 1):
            # Get a cuckoo by Lévy flight
            i = np.random.randint(0, self.num_nests)
            new_nest = self.get_cuckoo(i)
            
            # Choose a random nest to compare
            j = np.random.randint(0, self.num_nests)
            while j == i:
                j = np.random.randint(0, self.num_nests)
            
            # Replace j with new solution if better
            if new_nest[2] > self.nests[j][2]:
                self.nests[j] = new_nest
            
            # Abandon worst nests and build new ones
            self.abandon_worst_nests()
            
            # Update the best nest
            self.best_nest = self.get_best_nest()
            
            # Update history for convergence plots
            self.iteration_history.append(iteration)
            self.best_fitness_history.append(self.best_nest[2])
            avg_fitness = sum(nest[2] for nest in self.nests) / len(self.nests)
            self.avg_fitness_history.append(avg_fitness)
            
            if verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}/{max_iterations}: Best fitness = {self.best_nest[2]:.4f}, Avg fitness = {avg_fitness:.4f}")
        
        end_time = time.time()
        
        if verbose:
            print("\nOptimization completed!")
            print(f"Best solution found at x={self.best_nest[0]:.4f}, y={self.best_nest[1]:.4f}")
            print(f"Best fitness: {self.best_nest[2]:.4f}")
            print(f"Time taken: {end_time - start_time:.2f} seconds")
        
        return self.best_nest, self.iteration_history, self.best_fitness_history, self.avg_fitness_history


def main():
    parser = argparse.ArgumentParser(description='Run Cuckoo Search algorithm without visualization')
    parser.add_argument('--function', type=str, default='rastrigin', 
                        choices=['rastrigin', 'ackley', 'himmelblau', 'rosenbrock'],
                        help='Fitness function to optimize (default: rastrigin)')
    parser.add_argument('--num_nests', type=int, default=25,
                        help='Number of nests (default: 25)')
    parser.add_argument('--max_iterations', type=int, default=100,
                        help='Maximum number of iterations (default: 100)')
    parser.add_argument('--beta', type=float, default=1.5,
                        help='Lévy flight parameter (default: 1.5)')
    parser.add_argument('--pa', type=float, default=0.25,
                        help='Abandonment probability (default: 0.25)')
    parser.add_argument('--quiet', action='store_true',
                        help='Run in quiet mode (less output)')
    
    args = parser.parse_args()
    
    # Select function
    if args.function == 'ackley':
        func = ackley
        bounds = [(-5, 5), (-5, 5)]
        function_name = "Ackley Function"
    elif args.function == 'himmelblau':
        func = himmelblau
        bounds = [(-5, 5), (-5, 5)]
        function_name = "Himmelblau Function"
    elif args.function == 'rosenbrock':
        func = rosenbrock
        bounds = [(-2, 2), (-1, 3)]
        function_name = "Rosenbrock Function"
    else:
        func = rastrigin
        bounds = [(-5.12, 5.12), (-5.12, 5.12)]
        function_name = "Rastrigin Function"
    
    print(f"Running Cuckoo Search on {function_name}")
    print(f"Parameters: nests={args.num_nests}, iterations={args.max_iterations}, beta={args.beta}, pa={args.pa}")
    
    # Create and run algorithm
    cs = CuckooSearch(
        fitness_fn=func,
        bounds=bounds,
        num_nests=args.num_nests,
        pa=args.pa,
        beta=args.beta
    )
    
    best_nest, _, _, _ = cs.run(
        max_iterations=args.max_iterations,
        verbose=not args.quiet
    )
    
    print("\nFinal Result:")
    print(f"Best position: x={best_nest[0]:.6f}, y={best_nest[1]:.6f}")
    print(f"Best fitness: {best_nest[2]:.6f}")
    
    # For test functions, we can also compare with the known global optimum
    if args.function == 'rastrigin':
        global_optimum = 0  # Rastrigin optimal value is 0 at (0, 0)
        print(f"Global optimum: 0 (at x=0, y=0)")
    elif args.function == 'ackley':
        global_optimum = 0  # Ackley optimal value is 0 at (0, 0)
        print(f"Global optimum: 0 (at x=0, y=0)")
    elif args.function == 'himmelblau':
        global_optimum = 0  # Himmelblau has 4 global optima with value 0
        print(f"Global optimum: 0 (at multiple points)")
    elif args.function == 'rosenbrock':
        global_optimum = 0  # Rosenbrock optimal value is 0 at (1, 1)
        print(f"Global optimum: 0 (at x=1, y=1)")
    
    error = abs(best_nest[2] - global_optimum)
    print(f"Error from global optimum: {error:.6f}")


if __name__ == "__main__":
    main()
