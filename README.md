# Cuckoo Search for Optimization Problems

This repository contains implementations of the Cuckoo Search algorithm for various optimization problems, with a focus on scheduling and timetabling.

## Files

- `run_landscape_visualization.py` - Visualization of Cuckoo Search on 2D fitness landscapes
- `run_cuckoo_search.py` - Fast implementation of Cuckoo Search without visualization
- `cuckoo_scheduling.py` - Implementation of Cuckoo Search for job scheduling problems
- `production_scheduling.py` - Real-world application for production scheduling with constraints
- `sample_production_data.csv` - Sample data file for production scheduling

## Cuckoo Search Algorithm

Cuckoo Search is a nature-inspired metaheuristic optimization algorithm developed by Xin-She Yang and Suash Deb in 2009. It is based on the brood parasitism behavior of cuckoo birds, which lay their eggs in the nests of other host birds.

Key features of the algorithm:
- Each cuckoo lays one egg at a time in a randomly chosen nest
- The best nests with high-quality eggs (solutions) carry over to the next generation
- The number of host nests is fixed, and a host can discover a foreign egg with probability pa
- If a foreign egg is discovered, the host can either throw it away or abandon the nest and build a new one

The algorithm uses Lévy flights for generating new solutions, which allows for more efficient exploration of the search space.

## Scheduling Problems

This repository provides implementations for solving:

1. General job scheduling problems
2. Production scheduling with complex constraints:
   - Machine compatibility (jobs can only be processed on certain machines)
   - Precedence constraints (e.g., assembly must follow cutting)
   - Deadlines and tardiness penalties

The encoding used for scheduling problems is a permutation of jobs, where the order represents the priority for scheduling.

## Usage

### Fitness Landscape Visualization

```bash
python run_landscape_visualization.py --function rastrigin --num_nests 5 --max_iterations 10 --speed 5
```

### Fast Cuckoo Search

```bash
python run_cuckoo_search.py --function rastrigin --max_iterations 100
```

### Job Scheduling

```bash
python cuckoo_scheduling.py --num_jobs 10 --num_machines 2 --objective makespan
```

### Production Scheduling

Using the built-in example:
```bash
python production_scheduling.py --objective tardiness --max_iterations 100
```

Using a custom data file:
```bash
python production_scheduling.py --file sample_production_data.csv --objective makespan
```

## Parameters

Common parameters for all implementations:
- `--num_nests`: Number of nests (solutions) (default: 25-30)
- `--max_iterations`: Maximum number of iterations (default: 100)
- `--beta`: Lévy flight parameter (default: 1.5)
- `--pa`: Abandonment probability (default: 0.25)

Additional parameters for scheduling:
- `--objective`: Choose between 'makespan' or 'tardiness' optimization
- `--no_dependencies`: Ignore precedence constraints (for production scheduling)
- `--save_plot`: Save the schedule visualization to a file
- `--save_schedule`: Save the schedule details to a CSV file

## Data Format

For custom scheduling problems, the input CSV should include:
- `job`: Job name/identifier
- `duration`: Processing time required
- `compatible_machines`: Comma-separated list of machines that can process the job
- `deadline`: Optional deadline for job completion

## Examples

### Minimizing Makespan
```bash
python production_scheduling.py --objective makespan --max_iterations 200 --no_plot
```

### Minimizing Tardiness with Precedence Constraints
```bash
python production_scheduling.py --objective tardiness --max_iterations 150 --save_plot schedule.png
```

### Using Custom Data
```bash
python production_scheduling.py --file my_production_data.csv --objective tardiness --save_schedule output_schedule.csv
```

## License

This project is licensed under the MIT License - see the LICENSE file for details. 