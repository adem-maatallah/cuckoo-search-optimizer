#!/usr/bin/env python
import numpy as np
import matplotlib.pyplot as plt
import time
import random
import argparse

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# import your existing Cuckoo‐Search tuner
from hyperparameter_tuning import HyperparameterCuckooSearch

class SimulatedAnnealing:
    """
    Simulated Annealing for hyperparameter tuning.
    - iterations = CSA’s max_iterations
    - neighbor step size ~ 10% of range (like CSA’s Lévy scale)
    - accepts uphill with probability exp(Δ/T)
    - linear cooling from T0→Tfinal
    """
    def __init__(self,
                 model_type,
                 param_ranges,
                 X_train, y_train,
                 iterations,
                 T0=1.0,
                 Tfinal=1e-3,
                 cv=5,
                 random_state=0):
        self.model_type   = model_type
        self.param_ranges = param_ranges
        self.X_train      = X_train
        self.y_train      = y_train
        self.iterations   = iterations
        self.cv           = cv

        random.seed(random_state)
        np.random.seed(random_state)

        # initial solution: random hyperparameters
        self.current = {
            k: (random.randint(*v) if k in
                ('n_estimators','max_depth',
                 'min_samples_split','min_samples_leaf')
                 else random.uniform(*v))
            for k,v in param_ranges.items()
        }
        self.current_fitness = self._fitness(self.current)

        # record best
        self.best = self.current.copy()
        self.best_fitness = self.current_fitness

        # schedule
        self.T0     = T0
        self.Tfinal = Tfinal

        # histories
        self.iter_history = []
        self.best_hist    = []

    def _fitness(self, params):
        if self.model_type == 'rf':
            from sklearn.ensemble import RandomForestClassifier
            model = RandomForestClassifier(
                n_estimators=int(params['n_estimators']),
                max_depth=int(params['max_depth']) if params['max_depth']>0 else None,
                min_samples_split=int(params['min_samples_split']),
                min_samples_leaf=int(params['min_samples_leaf']),
                random_state=0)
        else:
            from sklearn.svm import SVC
            model = SVC(C=params['C'], gamma=params['gamma'],
                        kernel='rbf', random_state=0)
        from sklearn.model_selection import cross_val_score
        scores = cross_val_score(model,
                                 self.X_train, self.y_train,
                                 cv=self.cv,
                                 scoring='accuracy')
        return np.mean(scores)

    def _neighbor(self, sol):
        # small random step ~10% of each range
        nbr = sol.copy()
        for k,(mn,mx) in self.param_ranges.items():
            span = mx-mn
            if k in ('n_estimators','max_depth',
                     'min_samples_split','min_samples_leaf'):
                step = int(span*0.1)
                nbr[k] = int(
                    np.clip(nbr[k] + random.randint(-step,step), mn, mx)
                )
            else:
                nbr[k] = float(
                    np.clip(nbr[k] + random.uniform(-span*0.1, span*0.1),
                            mn, mx)
                )
        return nbr

    def run(self, verbose=False):
        for it in range(1, self.iterations+1):
            # linear temperature
            T = self.T0 + (self.Tfinal - self.T0)*(it/self.iterations)
            cand = self._neighbor(self.current)
            f_cand = self._fitness(cand)
            Δ = f_cand - self.current_fitness

            # accept if better or with prob exp(Δ/T)
            if Δ>0 or random.random() < np.exp(Δ/max(T,1e-12)):
                self.current = cand
                self.current_fitness = f_cand

            # update global best
            if self.current_fitness > self.best_fitness:
                self.best = self.current.copy()
                self.best_fitness = self.current_fitness

            # record
            self.iter_history.append(it)
            self.best_hist.append(self.best_fitness)

            if verbose and it%10==0:
                print(f"[ SA] It {it}/{self.iterations} – best={self.best_fitness:.4f}")

        return self.best, self.best_fitness

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument('--model', choices=['rf','svm'], default='rf')
    p.add_argument('--nests', type=int, default=30)
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--pa',    type=float, default=0.25)
    p.add_argument('--verbose', action='store_true')
    args = p.parse_args()

    # 1) load & split
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=0)
    scaler = StandardScaler().fit(X_tr)
    X_tr = scaler.transform(X_tr)
    X_te = scaler.transform(X_te)

    # 2) param ranges
    if args.model=='rf':
        param_ranges = {
          'n_estimators': (10,200),
          'max_depth':    (3,20),
          'min_samples_split':(2,20),
          'min_samples_leaf': (1,10)
        }
    else:
        param_ranges = {
          'C':     (0.1,100),
          'gamma': (0.001,1.0)
        }

    # 3) run CSA
    print("\n=== Cuckoo Search ===")
    csa = HyperparameterCuckooSearch(
      model_type=args.model,
      param_ranges=param_ranges,
      X_train=X_tr, y_train=y_tr,
      X_test=X_te,   y_test=y_te,
      num_nests=args.nests,
      pa=args.pa,
      beta=1.5
    )
    best_c, fit_c = csa.run(max_iterations=args.iters, verbose=args.verbose)

    # 4) run SA (fairly matched)
    print("\n=== Simulated Annealing ===")
    sa = SimulatedAnnealing(
      model_type=args.model,
      param_ranges=param_ranges,
      X_train=X_tr, y_train=y_tr,
      iterations=args.iters,
      T0=1.0,         # you can tune initial T0 if you like
      Tfinal=1e-3,
      cv=5
    )
    best_s, fit_s = sa.run(verbose=args.verbose)

    # 5) compare curves
    plt.figure(figsize=(8,5))
    plt.plot(csa.iteration_history, csa.best_fitness_history,
             'o-', label='Cuckoo Search', color='orange')
    plt.plot(csa.iteration_history, csa.avg_fitness_history,
         '--', label='CSA average')
    plt.plot(sa.iter_history,       sa.best_hist,
             's--',label='Simulated Annealing', color='teal')
    plt.xlabel('Iteration')
    plt.ylabel('Best CV Accuracy')
    plt.title('CSA vs SA Hyperparameter Tuning')
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # summary
    print(f"\nCSA best = {fit_c:.4f}  params={best_c}")
    print(f" SA best = {fit_s:.4f}  params={best_s}")
