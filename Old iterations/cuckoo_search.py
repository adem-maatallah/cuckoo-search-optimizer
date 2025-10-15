import random
import networkx as nx
import numpy as np
import math
import datetime
import pandas as pd

class Cuckoo:
    def __init__(self, path, G, eps = 0.9):
        self.path = path
        self.G = G
        self.nodes = list(G.nodes)
        self.eps = eps
        self.fitness = self.calculate_fitness()
    
    """
    Function to Compute fitness value.
    """   
    def calculate_fitness(self):
        fitness = 0.0
        
        for i in range(1, len(self.path)):
            curr_node = self.path[i-1]
            next_node = self.path[i]
            if self.G.has_edge(curr_node, next_node):
                fitness += self.G[curr_node][next_node]['weight']
            else:
                fitness += 0
        fitness = np.power(abs(fitness + self.eps), 2)
        return fitness

    def generate_new_path(self):
        """
        This function generates a random solution (a random path) in the graph
        """
        nodes = list(self.G.nodes)
        start = nodes[0]
        end = nodes[-1]
        samples = list(nx.all_simple_paths(self.G, start, end))
        for i in range(len(samples)):
            if len(samples[i]) != len(nodes):
                extra_nodes = [node for node in nodes if node not in samples[i]]
                random.shuffle(extra_nodes)
                samples[i] = samples[i] + extra_nodes

        sample_node = random.choice(samples)
        return sample_node

class CuckooSearch:
    def __init__(self, G, num_nests=25, max_iterations=100, beta=1.5, pa=0.25):
        """
        Initialize the Cuckoo Search algorithm
        
        Parameters:
        -----------
        G : networkx.DiGraph
            The directed graph to solve
        num_nests : int
            Number of nests (solutions)
        max_iterations : int
            Maximum number of iterations
        beta : float
            Lévy flight parameter (usually between 1 and 3)
        pa : float
            Probability of abandonment (discovery rate)
        """
        self.G = G
        self.nodes = list(G.nodes)
        self.num_nests = num_nests
        self.max_iterations = max_iterations
        self.beta = beta
        self.pa = pa
        # Initialize nests (each nest contains a Cuckoo solution)
        self.nests = [Cuckoo(self.generate_initial_solution(), self.G) for _ in range(self.num_nests)]
        self.best_nest = None
        self.test_results = []
        self.test_cases = 0
    
    def generate_initial_solution(self):
        """Generate an initial random solution"""
        return random.sample(self.nodes, len(self.nodes))
    
    def get_best_nest(self):
        """Find the nest with the best fitness"""
        self.nests.sort(key=lambda x: x.fitness, reverse=True)
        return self.nests[0]
    
    def levy_flight(self):
        """
        Generate a step using Lévy flight
        Returns a step size based on Lévy distribution
        """
        sigma = (math.gamma(1 + self.beta) * np.sin(np.pi * self.beta / 2) / 
                (math.gamma((1 + self.beta) / 2) * self.beta * 2**((self.beta - 1) / 2)))**(1 / self.beta)
        u = np.random.normal(0, sigma, 1)[0]
        v = np.random.normal(0, 1, 1)[0]
        step = u / (abs(v)**(1 / self.beta))
        return step
    
    def get_cuckoo_by_levy_flight(self, current_nest):
        """Generate a new solution via Lévy flights"""
        step_size = self.levy_flight()
        
        # Create a new path by modifying the current path
        new_path = current_nest.path.copy()
        
        # Choose a random pair of indices to swap
        if len(new_path) > 1:
            # More random swaps for larger steps
            num_swaps = max(1, int(abs(step_size) % 5))
            for _ in range(num_swaps):
                i, j = random.sample(range(len(new_path)), 2)
                new_path[i], new_path[j] = new_path[j], new_path[i]
        
        # Occasionally use the helper method for global exploration
        if random.random() < 0.2:
            new_path = current_nest.generate_new_path()
            
        return Cuckoo(new_path, self.G)
    
    def abandon_worst_nests(self):
        """Abandon a fraction of worse nests and build new ones"""
        self.nests.sort(key=lambda x: x.fitness, reverse=True)
        
        # Keep the best nests, replace the worst ones
        num_to_keep = int(self.num_nests * (1 - self.pa))
        
        # Keep the best nests
        best_nests = self.nests[:num_to_keep]
        
        # Generate new nests to replace the abandoned ones
        new_nests = [Cuckoo(self.generate_initial_solution(), self.G) 
                    for _ in range(self.num_nests - num_to_keep)]
        
        # Combine the kept and new nests
        self.nests = best_nests + new_nests
    
    def optimize(self):
        """Run the optimization process"""
        for iteration in range(self.max_iterations):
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
        
        # Prepare final path (only until the last node)
        best_path = self.best_nest.path
        last_node = list(self.G.nodes)[-1]
        last_node_index = best_path.index(last_node) + 1
        
        return best_path[:last_node_index], self.best_nest.fitness
    
if __name__ == "__main__":
    """
    Example usage
    """
    Gn = nx.DiGraph()

    #Add nodes to the graph
    for i in range(11):
        Gn.add_node(i)
        
    edges = [(0, 1,{'weight': 1}), (1, 3,{'weight': 2}), (1, 2,{'weight': 1}),(2, 4,{'weight': 2}),
            (3, 2,{'weight': 2}),(3, 4,{'weight': 1}),(3, 5,{'weight': 2}),(3, 7,{'weight': 4}),
            (4, 5,{'weight': 1}),(4, 6,{'weight': 2}),(5, 7,{'weight': 2}),(5, 8,{'weight': 3}),
            (6, 7,{'weight': 1}),(7, 9,{'weight': 2}),(8, 10,{'weight': 2}),(9, 10,{'weight': 1})]

    Gn.add_edges_from(edges)

    csa = CuckooSearch(Gn, num_nests=30, max_iterations=1000, beta=1.5, pa=0.25)

    start = datetime.datetime.now()
    best_path, best_fitness = csa.optimize()
    end = datetime.datetime.now()

    csa_time = end - start

    csa_test_data = pd.DataFrame(csa.test_results,columns = ["iterations","fitness_value","test_cases"])

    print("Optimal path: ", best_path)
    print("Optimal path cost: ", best_fitness)
    print("CSA total Exec time => ", csa_time.total_seconds())
    csa_test_data.to_csv("csa_test_data_results.csv")