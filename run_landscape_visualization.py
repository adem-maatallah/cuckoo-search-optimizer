import argparse
from fitness_landscape_visualization import FitnessLandscapeVisualization, rastrigin, ackley, himmelblau, rosenbrock

def main():
    parser = argparse.ArgumentParser(description='Run Cuckoo Search visualization on fitness landscapes')
    parser.add_argument('--function', type=str, default='rastrigin', choices=['rastrigin', 'ackley', 'himmelblau', 'rosenbrock'],
                        help='Fitness function to optimize (default: rastrigin)')
    parser.add_argument('--num_nests', type=int, default=25,
                        help='Number of nests (default: 25)')
    parser.add_argument('--max_iterations', type=int, default=50,
                        help='Maximum number of iterations (default: 50)')
    parser.add_argument('--beta', type=float, default=1.5,
                        help='Lévy flight parameter (default: 1.5)')
    parser.add_argument('--pa', type=float, default=0.25,
                        help='Abandonment probability (default: 0.25)')
    parser.add_argument('--interval', type=int, default=2000,
                        help='Animation interval in ms (default: 2000)')
    parser.add_argument('--step_delay', type=float, default=1.0,
                        help='Delay between steps within an iteration (default: 1.0)')
    parser.add_argument('--speed', type=float, default=1.0,
                        help='Speed multiplier: values > 1 speed up, values < 1 slow down (default: 1.0)')
    parser.add_argument('--save', type=str, default=None,
                        help='Save animation to file (e.g., "animation.mp4" or "final.png")')
    
    args = parser.parse_args()
    
    # Apply speed multiplier to interval and step_delay
    interval = int(args.interval / args.speed)
    step_delay = args.step_delay / args.speed
    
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
    
    # Create and run visualization
    vis = FitnessLandscapeVisualization(
        fitness_fn=func,
        bounds=bounds,
        num_nests=args.num_nests,
        max_iterations=args.max_iterations,
        beta=args.beta,
        pa=args.pa,
        interval=interval,
        step_delay=step_delay,
        function_name=function_name
    )
    
    if args.save:
        print(f"Saving visualization to {args.save}...")
        vis.run_visualization(save=True, filename=args.save)
    else:
        print("Running interactive visualization...")
        vis.run_visualization()

if __name__ == "__main__":
    main()