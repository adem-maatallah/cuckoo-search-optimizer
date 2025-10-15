#!/usr/bin/env python
import numpy as np
import matplotlib.pyplot as plt
import argparse
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# import your existing CSA tuner
from hyperparameter_tuning import HyperparameterCuckooSearch

def main():
    p = argparse.ArgumentParser(
        description="CSA parameter‐sweep comparison on hyperparameter tuning")
    p.add_argument('--model',   choices=['rf','svm'], default='rf',
                   help="Model type: rf or svm")
    p.add_argument('--iters',   type=int, default=50,
                   help="Number of CSA iterations")
    p.add_argument('--test_size', type=float, default=0.2,
                   help="Fraction held out for testing")
    # the three parameters we’ll sweep
    p.add_argument('--pa',      nargs='+', type=float,
                   default=[0.1, 0.25, 0.5],
                   help="Discovery rates to compare")
    p.add_argument('--beta',    nargs='+', type=float,
                   default=[1.1, 1.5, 2.0],
                   help="Lévy-flight betas to compare")
    p.add_argument('--nests',   nargs='+', type=int,
                   default=[10, 30, 50],
                   help="Population sizes to compare")
    args = p.parse_args()

    # 1) load & split
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, random_state=0)
    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr)
    X_te = scaler.transform(X_te)

    # 2) parameter ranges
    if args.model == 'rf':
        param_ranges = {
            'n_estimators':      (10, 200),
            'max_depth':         (3, 20),
            'min_samples_split': (2, 20),
            'min_samples_leaf':  (1, 10),
        }
    else:
        param_ranges = {
            'C':     (0.1, 100),
            'gamma': (0.001, 1.0),
        }

    # defaults for the two you’re not sweeping
    default_pa    = args.pa[1]    # e.g. 0.25
    default_beta  = args.beta[1]  # e.g. 1.5
    default_nests = args.nests[1] # e.g. 30

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sweeps = [
        ('pa',    args.pa,    default_beta, default_nests, axes[0]),
        ('beta',  args.beta,  default_pa,   default_nests, axes[1]),
        ('nests', args.nests, default_pa,   default_beta,  axes[2]),
    ]

    for name, vals, fixed1, fixed2, ax in sweeps:
        for v in vals:
            # build CSA with the one parameter = v, others = fixed
            kwargs = dict(
                model_type=args.model,
                param_ranges=param_ranges,
                X_train=X_tr, y_train=y_tr,
                X_test=X_te,   y_test=y_te
            )
            # assign pa, beta, num_nests in the right order
            if name=='pa':
                kwargs.update(pa=v, beta=fixed1, num_nests=fixed2)
            elif name=='beta':
                kwargs.update(pa=fixed1, beta=v, num_nests=fixed2)
            else:  # name=='nests'
                kwargs.update(pa=fixed1, beta=fixed2, num_nests=v)

            csa = HyperparameterCuckooSearch(**kwargs)
            csa.run(max_iterations=args.iters, verbose=False)

            ax.plot(csa.iteration_history,
                    csa.best_fitness_history,
                    label=f"{name}={v}")

        ax.set_title(f"Varying {name}")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best CV Accuracy")
        ax.grid(alpha=0.3)
        ax.legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
