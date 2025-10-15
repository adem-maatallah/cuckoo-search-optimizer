import numpy as np
import matplotlib.pyplot as plt
import argparse
import time
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import math
import random

class HyperparameterNest:
    """Represents a solution (hyperparameter set) in the Cuckoo Search algorithm"""
    def __init__(self, params, param_ranges, model_type, X_train, y_train, cv=5):
        self.params = params 
        self.param_ranges = param_ranges
        self.model_type = model_type
        self.X_train = X_train
        self.y_train = y_train
        self.cv = cv
        self.fitness = self.calculate_fitness()
        
    def calculate_fitness(self):
        """Calculate fitness using cross-validation accuracy"""
        if self.model_type == 'rf':
            model = RandomForestClassifier(
                n_estimators=int(self.params['n_estimators']),
                max_depth=int(self.params['max_depth']) if self.params['max_depth'] > 0 else None,
                min_samples_split=int(self.params['min_samples_split']),
                min_samples_leaf=int(self.params['min_samples_leaf']),
                random_state=42
            )
        elif self.model_type == 'svm':
            model = SVC(
                C=self.params['C'],
                kernel='rbf',
                gamma=self.params['gamma'],
                random_state=42
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        # Use cross-validation to get performance estimate
        try:
            scores = cross_val_score(model, self.X_train, self.y_train, cv=self.cv, scoring='accuracy')
            return np.mean(scores)
        except Exception as e:
            print(f"Error evaluating model: {e}")
            return 0.0  
    


class HyperparameterCuckooSearch:
    """Implementation of Cuckoo Search for hyperparameter optimization"""
    def __init__(self, model_type, param_ranges, X_train, y_train, X_test=None, y_test=None, 
                        num_nests=30, pa=0.25, beta=1.5):
        """
        Initialize Cuckoo Search algorithm for hyperparameter tuning

        Parameters:
        model_type : str
            Type of model to optimize ('rf' for Random Forest, 'svm' for SVM)
        param_ranges : dict
            Dictionary of parameter ranges {param_name: (min_val, max_val)}
        X_train, y_train : array-like
            Training data and labels
        X_test, y_test : array-like, optional
            Test data and labels for final evaluation
        num_nests : int
            Number of nests (solutions)
        pa : float
            Abandonment probability (discovery rate)
        beta : float
            Lévy flight parameter
        """
        self.model_type = model_type
        self.param_ranges = param_ranges
        self.X_train = X_train
        self.y_train = y_train
        self.X_test = X_test
        self.y_test = y_test
        self.num_nests = num_nests
        self.pa = pa
        self.beta = beta
     
        self.nests = self.initialize_nests()
        self.best_nest = max(self.nests, key=lambda n: n.fitness)
        self.iteration_history = []
        self.best_fitness_history = []
        self.avg_fitness_history = []

    def initialize_nests(self):
        """Initialize nests with random hyperparameter values"""
        nests = []
        print("\nInitializing hyperparameter nests:")
        for i in range(self.num_nests):
            params = {}
            for param_name, (min_val, max_val) in self.param_ranges.items():
                # Generate random value within range
                if param_name in ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']:
                    params[param_name] = int(random.uniform(min_val, max_val))
                else:
                    params[param_name] = random.uniform(min_val, max_val)
      
            nest = HyperparameterNest(
                params=params,
                param_ranges=self.param_ranges,
                model_type=self.model_type,
                X_train=self.X_train,
                y_train=self.y_train)
            nests.append(nest)
            print(f"Nest {i}: Params={nest.params}, Fitness={nest.fitness:.4f}")
        return nests
    
    def levy_flight(self):
        """Generate a step using Lévy flight distribution"""
        sigma = (math.gamma(1 + self.beta) * np.sin(np.pi * self.beta / 2) / 
                (math.gamma((1 + self.beta) / 2) * self.beta * 2**((self.beta - 1) / 2)))**(1 / self.beta)
        u = np.random.normal(0, sigma, len(self.param_ranges))
        v = np.random.normal(0, 1, len(self.param_ranges))
        step = u / (abs(v)**(1 / self.beta))
        return step
    
    def get_cuckoo(self, i):
        """Generate a new solution for nest i via Lévy flights"""
        nest = self.nests[i]
        step = self.levy_flight()
        new_params = {}
        param_keys = list(nest.params.keys())

        for j, param_name in enumerate(param_keys):
            min_val, max_val = self.param_ranges[param_name]
            # Scale the step by a factor related to the parameter range
            scale_factor = (max_val - min_val) * 0.1
            # New parameter value
            new_params[param_name] = nest.params[param_name] + step[j] * scale_factor
        new_nest = HyperparameterNest(
            params=new_params,
            param_ranges=self.param_ranges,
            model_type=self.model_type,
            X_train=self.X_train,
            y_train=self.y_train
        )
        
        print(f"\nLévy flight from nest {i}:")
        print(f"Original params: {nest.params}, \nFitness: {nest.fitness:.4f}")
        print(f"New params: {new_nest.params}, \nFitness: {new_nest.fitness:.4f}")
        
        return new_nest
    
    def abandon_worst_nests(self):
        """Abandon a fraction of worse nests and build new ones"""
        # Sort nests by fitness (descending)
        self.nests.sort(key=lambda x: x.fitness, reverse=True)
        ## N logN compexity
        # Keep track of the best nest
        self.best_nest = self.nests[0]
        
        print(f"\nBest nest: Params={self.best_nest.params}, Fitness={self.best_nest.fitness:.4f}")
        
        num_to_keep = int(self.num_nests * (1 - self.pa))
        best_nests = self.nests[:num_to_keep]
        
        # Generate new nests to replace the abandoned ones
        new_nests = []
        print("\nCreating new parameter sets:")
        for i in range(self.num_nests - num_to_keep):
            # Generate random parameters within ranges
            params = {}
            for param_name, (min_val, max_val) in self.param_ranges.items():
                if param_name in ['n_estimators', 'max_depth', 'min_samples_split', 'min_samples_leaf']:
                    # Integer parameters
                    params[param_name] = int(random.uniform(min_val, max_val))
                else:
                    # Float parameters
                    params[param_name] = random.uniform(min_val, max_val)
            
            new_nest = HyperparameterNest(
                params=params,
                param_ranges=self.param_ranges,
                model_type=self.model_type,
                X_train=self.X_train,
                y_train=self.y_train
            )
            new_nests.append(new_nest)
            print(f"New nest {i}: Params={new_nest.params}, Fitness={new_nest.fitness:.4f}")
        
        self.nests = best_nests + new_nests
    
    def run(self, max_iterations=50, verbose=True):
        """Run the Cuckoo Search algorithm"""
        start_time = time.time()
        
        for iteration in range(1, max_iterations + 1):
            if verbose:
                print(f"\n=== Iteration {iteration}/{max_iterations} ===")
            
            # Get a cuckoo by Lévy flight
            i = random.randint(0, self.num_nests - 1)
            new_nest = self.get_cuckoo(i)
            # Choose a random nest to compare it needs to be different from i
            j = random.randint(0, self.num_nests - 1)
            while j == i:
                j = random.randint(0, self.num_nests - 1)

            if new_nest.fitness > self.nests[j].fitness:
                if verbose:
                    print(f"\nReplacing nest {j} (fitness={self.nests[j].fitness:.4f}) with new nest (fitness={new_nest.fitness:.4f})")
                self.nests[j] = new_nest
            else:
                if verbose:
                    print(f"\nKeeping original nest {j} (better fitness={self.nests[j].fitness:.4f} vs {new_nest.fitness:.4f})")
            # Abandon worst nests 
            self.abandon_worst_nests()
            
            # Update history for convergence plots
            self.iteration_history.append(iteration)
            self.best_fitness_history.append(self.best_nest.fitness)
            avg_fitness = sum(nest.fitness for nest in self.nests) / len(self.nests)
            self.avg_fitness_history.append(avg_fitness)
            
            if verbose and iteration % 5 == 0:
                print(f"Iteration {iteration}/{max_iterations}: Best accuracy = {self.best_nest.fitness:.4f}")
        
        end_time = time.time()
        
        if verbose:
            print("\nOptimization completed!")
            print(f"Best hyperparameters: {self.best_nest.params}")
            print(f"Best CV accuracy: {self.best_nest.fitness:.4f}")
            print(f"Time taken: {end_time - start_time:.2f} seconds")
        
        # If test data is provided, evaluate on test set
        if self.X_test is not None and self.y_test is not None:
            self.evaluate_on_test_set()
            
        return self.best_nest.params, self.best_nest.fitness
    
    def evaluate_on_test_set(self):
        """Evaluate the best model on the test set"""
        best_params = self.best_nest.params
        
        if self.model_type == 'rf':
            model = RandomForestClassifier(
                n_estimators=int(best_params['n_estimators']),
                max_depth=int(best_params['max_depth']) if best_params['max_depth'] > 0 else None,
                min_samples_split=int(best_params['min_samples_split']),
                min_samples_leaf=int(best_params['min_samples_leaf']),
                random_state=42
            )
        elif self.model_type == 'svm':
            model = SVC(
                C=best_params['C'],
                kernel='rbf',
                gamma=best_params['gamma'],
                random_state=42
            )
            
        # Train on full training set
        model.fit(self.X_train, self.y_train)
        
        # Predict on test set
        y_pred = model.predict(self.X_test)
        
        # Calculate metrics
        accuracy = accuracy_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        recall = recall_score(self.y_test, y_pred)
        f1 = f1_score(self.y_test, y_pred)
        
        print("\nTest Set Performance:")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        return accuracy, precision, recall, f1
    
    def plot_convergence(self):
        """Plot the convergence of the optimization process"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.iteration_history, self.best_fitness_history, 'b-', 
                label='Best Accuracy', marker='o', markersize=3)
        plt.plot(self.iteration_history, self.avg_fitness_history, 'r--', 
                label='Average Accuracy', alpha=0.7)
        plt.title(f'Hyperparameter Optimization Convergence ({self.model_type.upper()})', fontsize=14)
        plt.xlabel('Iteration', fontsize=12)
        plt.ylabel('Accuracy', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Cuckoo Search for Hyperparameter Tuning')
    parser.add_argument('--model', type=str, choices=['rf', 'svm'], default='rf',
help='Model type: rf (Random Forest) or svm (Support Vector Machine)')
    parser.add_argument('--num_nests', type=int, default=10,
    help='Number of nests (default: 10)')
    parser.add_argument('--max_iterations', type=int, default=20,
    help='Maximum number of iterations (default: 20)')
    parser.add_argument('--beta', type=float, default=1.5,
    help='Lévy flight parameter (default: 1.5)')
    parser.add_argument('--pa', type=float, default=0.25,
help='Abandonment probability (default: 0.25)')
    parser.add_argument('--test_size', type=float, default=0.2,
help='Test set proportion (default: 0.2)')
    parser.add_argument('--no_plot', action='store_true',
help='Skip plotting convergence')
    
    args = parser.parse_args()
    ######Data Preperation######
    # Load breast cancer dataset
    print("Loading breast cancer dataset...")
    data = load_breast_cancer()
    X, y = data.feature_names, data.target
    
    # Convert to numpy arrays (if they aren't already)
    X = np.array(data.data)
    y = np.array(data.target)
    # Split data into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42
    )
    
    # Standardization
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"Dataset info: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Define parameter ranges for different models
    if args.model == 'rf':
        param_ranges = {
            'n_estimators': (10, 200),
            'max_depth': (3, 20),
            'min_samples_split': (2, 20),
            'min_samples_leaf': (1, 10)
        }
    elif args.model == 'svm':
        param_ranges = {
            'C': (0.1, 100),
            'gamma': (0.001, 1.0)
        }
    
    print(f"\nRunning Cuckoo Search optimization for {args.model.upper()} model")
    print(f"Parameter ranges: {param_ranges}")
    
    # Initialize and run the Cuckoo Search algorithm
    cs = HyperparameterCuckooSearch(
        model_type=args.model,
        param_ranges=param_ranges,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        num_nests=args.num_nests,
        pa=args.pa,
        beta=args.beta
    )
    
    best_params, best_fitness = cs.run(max_iterations=args.max_iterations)
    
    print("\nBest hyperparameters:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    print(f"CV Accuracy: {best_fitness:.4f}")
    
    # Plot convergence
    if not args.no_plot:
        cs.plot_convergence()


if __name__ == "__main__":
    main() 