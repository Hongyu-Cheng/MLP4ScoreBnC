import os
import re
import numpy as np
import torch
import multiprocessing
from functools import partial
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import t as student_t
from scipy.optimize import curve_fit
import argparse
import random
from datetime import datetime

from IP import IP, CutScoringPolicyMLP

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 14,
    'legend.fontsize': 12,
    'xtick.labelsize': 12,
    'ytick.labelsize': 12,
    'axes.grid': True,
    'grid.linestyle': '--',
    'grid.alpha': 0.3,
})
from GenerateIP import generate_packing_IP

random.seed(0)
np.random.seed(0)

def g(N, a, b):
    return a * np.sqrt(1 / N) + b

def evaluate_instance(instance_path, policy, num_iterations=3, cuts_per_iteration=2):
    try:
        data = np.load(instance_path)
        A, b, c = data['A'], data['b'], data['c']
        n_vars = A.shape[1]
        L = [0] * n_vars
        U = [np.inf] * n_vars
        ip_instance = IP(A, b, c, L=L, U=U)
        
        for _ in range(num_iterations):
            added = ip_instance.select_and_add_cuts(policy=policy, k=cuts_per_iteration)
            if not added:
                break

        final_stats = ip_instance.solve_milp()
        
        if final_stats:
            return final_stats.get('nodes', 0)
        else:
            return 0
            
    except Exception as e:
        print(f"Warning: Failed to process {os.path.basename(instance_path)}. Error: {e}")
        return 0

def run_evaluation_and_plot(args):
    n_samples = args.n_samples
    num_iterations = args.num_iterations
    cuts_per_iteration = args.cuts_per_iteration

    log_filename = "results.txt"
    with open(log_filename, 'a') as f:
        f.write("="*60 + "\n")
        f.write(f"Log Entry: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Arguments: --n_samples {n_samples} --num_iterations {num_iterations} --cuts_per_iteration {cuts_per_iteration}\n")
        f.write("="*60 + "\n\n")

    model_path = 'data/models/trained_mlp_policy.pth'
    if not os.path.exists(model_path):
        print(f"Error: Trained model not found at {model_path}")
        return
        
    policy = CutScoringPolicyMLP(input_size=2)
    policy.load_state_dict(torch.load(model_path, weights_only=True))
    policy.eval()
    print("Trained policy loaded successfully.")

    train_dir = 'data/train'
    test_dir = 'data/test'
    all_train_files = sorted([os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith('.npz')])
    all_test_files = sorted([os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith('.npz')])

    if len(all_train_files) < n_samples or len(all_test_files) < n_samples:
        print(f"Error: Not enough instance files for sampling. Have {len(all_train_files)} train and {len(all_test_files)} test, need to sample {n_samples}.")
        return

    NUM_RUNS = getattr(args, 'num_runs', 10)
    num_processes = max(1, multiprocessing.cpu_count())
    print(f"\nEvaluating {n_samples} train and test instances over {NUM_RUNS} random runs using {num_processes} processes...")

    eval_func_with_policy = partial(
        evaluate_instance,
        policy=policy,
        num_iterations=num_iterations,
        cuts_per_iteration=cuts_per_iteration
    )

    all_runs_f_N = [] # Store f(N) from all runs

    with multiprocessing.Pool(processes=num_processes) as pool:
        for i in range(NUM_RUNS):
            print(f"\n--- Run {i + 1}/{NUM_RUNS} ---")

            np.random.shuffle(all_train_files)
            np.random.shuffle(all_test_files)
            
            train_files_run = all_train_files[:n_samples]
            test_files_run = all_test_files[:n_samples]

            print("\nProcessing training instances...")
            v_train_run = list(tqdm(pool.imap(eval_func_with_policy, train_files_run), total=len(train_files_run)))
            
            print("\nProcessing testing instances...")
            v_test_run = list(tqdm(pool.imap(eval_func_with_policy, test_files_run), total=len(test_files_run)))

            # Calculate f(N) for this run
            f_N_this_run = []
            N_values_run = np.linspace(1, n_samples, n_samples).astype(int)
            for N in N_values_run:
                sum_train_v = sum(v_train_run[:N])
                sum_test_v = sum(v_test_run[:N])
                f_N = abs(sum_train_v - sum_test_v) / N if N > 0 else 0
                f_N_this_run.append(f_N)
            
            all_runs_f_N.append(f_N_this_run)
            
            with open(log_filename, 'a') as f:
                f.write(f"--- Raw Data for Run {i + 1}/{NUM_RUNS} ---\n")
                f.write("N,f(N)\n")
                for n_val, fn_val in zip(N_values_run, f_N_this_run):
                    f.write(f"{n_val},{fn_val:.4f}\n")
                f.write("\n")

    print("\nCalculating average f(N) values across all runs...")
    N_values = np.linspace(1, n_samples, n_samples).astype(int)
    f_N_results = np.mean(all_runs_f_N, axis=0)


    print("\nFitting function g(N) to the data...")
    log_content_fit = []
    try:
        initial_guesses = [10.0, 10.0]
        bounds = (0, np.inf) 
        
        params, _ = curve_fit(g, N_values, f_N_results, p0=initial_guesses, bounds=bounds)
        a_fit, b_fit = params

        g_N_fitted = g(N_values, a_fit, b_fit)

        residuals = f_N_results - g_N_fitted
        ss_res = np.sum(residuals**2)
        ss_tot = np.sum((f_N_results - np.mean(f_N_results))**2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        print("Fitting successful.")
        param_text = f'Fitted g(N):\na = {a_fit:.2f}\nb = {b_fit:.2f}\nR² = {r_squared:.3f}'

        log_content_fit.append("--- Averaged and Fitted Results ---\n")
        log_content_fit.append("Fit Successful: Yes\n")
        log_content_fit.append(f"Fitted a = {a_fit:.4f}\n")
        log_content_fit.append(f"Fitted b = {b_fit:.4f}\n")
        log_content_fit.append(f"R-squared = {r_squared:.4f}\n\n")
        log_content_fit.append("N,f(N)_avg,g(N)_fitted\n")
        for n_val, fn_val, gn_val in zip(N_values, f_N_results, g_N_fitted):
            log_content_fit.append(f"{n_val},{fn_val:.4f},{gn_val:.4f}\n")
        
    except RuntimeError:
        print("Curve fitting failed. Plotting empirical data only.")
        g_N_fitted = None
        r_squared = None
        param_text = "Curve fitting failed"

        log_content_fit.append("--- Averaged and Fitted Results ---\n")
        log_content_fit.append("Fit Successful: No\n\n")
        log_content_fit.append("N,f(N)_avg\n")
        for n_val, fn_val in zip(N_values, f_N_results):
            log_content_fit.append(f"{n_val},{fn_val:.4f}\n")

    with open(log_filename, 'a') as f:
        f.writelines(log_content_fit)
        f.write("\n" + "="*60 + "\nEnd of Entry\n" + "="*60 + "\n\n")

    print("\nGenerating plot...")
    plt.figure(figsize=(12, 7))
    
    plt.plot(N_values, f_N_results, 'o', markersize=4, label='Empirical f(N)')
    
    if g_N_fitted is not None:
        plt.plot(N_values, g_N_fitted, '-', color='red', linewidth=2, label=f'Fitted g(N) (R²={r_squared:.3f})')

    plt.title('Policy Generalization: Empirical f(N) vs. Fitted g(N)')
    plt.xlabel('Number of Instances (N)')
    plt.ylabel('f(N) = |Avg Train Nodes - Avg Test Nodes|')
    plt.grid(True, which='both', linestyle='--')
    plt.legend()

    plot_filename = 'generalization_plot_with_fit.png'
    plt.savefig(plot_filename)
    print(f"Plot saved to {plot_filename}")


def _parse_distributions(dist_str):
    """Parse a comma-separated distribution spec string into [(m,n,label), ...].
    Accepts tokens like '10x20', 'm10_n20', '10,20'."""
    dists = []
    tokens = [t.strip() for t in dist_str.split(',') if t.strip()]
    for tok in tokens:
        nums = re.findall(r"\d+", tok)
        if len(nums) < 2:
            print(f"Warning: Could not parse distribution token '{tok}', skipping.")
            continue
        m, n = int(nums[0]), int(nums[1])
        label = f"m{m}_n{n}"
        dists.append((m, n, label))
    return dists


def run_multi_evaluation_and_plot(args):
    dist_specs = _parse_distributions(args.dists)
    if not dist_specs:
        print("Error: No valid distributions parsed from --dists.")
        return

    data_root = args.data_root
    models_root = args.models_root
    shared_model_path = args.shared_model_path.strip()
    if hasattr(args, 'latex') and args.latex:
        try:
            matplotlib.rc('text', usetex=True)
            matplotlib.rcParams['font.family'] = 'serif'
            matplotlib.rcParams['text.latex.preamble'] = r'\usepackage{amsmath}'
        except Exception:
            print('Warning: LaTeX rendering requested but could not be enabled. Falling back to mathtext.')
    n_samples = args.n_samples
    num_iterations = args.num_iterations
    cuts_per_iteration = args.cuts_per_iteration
    NUM_RUNS = args.num_runs
    num_processes = max(1, multiprocessing.cpu_count())

    plt.figure(figsize=(12, 7))

    log_filename = "results_multi.txt"
    with open(log_filename, 'a') as f:
        f.write("="*60 + "\n")
        f.write(f"Multi-Log Entry: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Arguments: --dists {args.dists} --n_samples {n_samples} --num_iterations {num_iterations} --cuts_per_iteration {cuts_per_iteration} --num_runs {NUM_RUNS}\n")
        f.write("="*60 + "\n\n")

    legend_entries = []

    plots_dir = os.path.join(os.getcwd(), 'plot')
    os.makedirs(plots_dir, exist_ok=True)

    for (m, n, label) in dist_specs:
        train_dir = os.path.join(data_root, label, 'train')
        test_dir = os.path.join(data_root, label, 'test')
        model_path = shared_model_path if shared_model_path else os.path.join(models_root, label, 'trained_mlp_policy.pth')

        print(f"\n=== Evaluating distribution {label} (m={m}, n={n}) ===")
        if not os.path.exists(model_path):
            print(f"Warning: Model not found at {model_path}. Skipping {label}.")
            continue
        if not os.path.isdir(train_dir) or not os.path.isdir(test_dir):
            print(f"Warning: Dataset folders missing for {label}. Expected {train_dir} and {test_dir}. Skipping.")
            continue

        policy = CutScoringPolicyMLP(input_size=2)
        policy.load_state_dict(torch.load(model_path, weights_only=True))
        policy.eval()

        all_train_files = sorted([os.path.join(train_dir, f) for f in os.listdir(train_dir) if f.endswith('.npz')])
        all_test_files = sorted([os.path.join(test_dir, f) for f in os.listdir(test_dir) if f.endswith('.npz')])
        if not all_train_files or not all_test_files:
            print(f"Warning: No .npz files found under {train_dir} or {test_dir}. Skipping {label}.")
            continue

        max_available = min(n_samples, len(all_train_files), len(all_test_files))
        if max_available <= 0:
            print(f"Warning: No available samples for {label}. Skipping.")
            continue

        print(f"Using up to {max_available} instances. Running {NUM_RUNS} random runs with {num_processes} processes.")

        eval_func_with_policy = partial(
            evaluate_instance,
            policy=policy,
            num_iterations=num_iterations,
            cuts_per_iteration=cuts_per_iteration
        )

        all_runs_f_N = []
        with multiprocessing.Pool(processes=num_processes) as pool:
            for i in range(NUM_RUNS):
                print(f"--- {label}: Run {i + 1}/{NUM_RUNS} ---")
                np.random.shuffle(all_train_files)
                np.random.shuffle(all_test_files)
                train_files_run = all_train_files[:max_available]
                test_files_run = all_test_files[:max_available]

                v_train_run = list(tqdm(pool.imap(eval_func_with_policy, train_files_run), total=len(train_files_run), desc=f'{label} train'))
                v_test_run = list(tqdm(pool.imap(eval_func_with_policy, test_files_run), total=len(test_files_run), desc=f'{label} test'))

                f_N_this_run = []
                N_values_run = np.linspace(1, max_available, max_available).astype(int)
                for N in N_values_run:
                    sum_train_v = sum(v_train_run[:N])
                    sum_test_v = sum(v_test_run[:N])
                    f_N = abs(sum_train_v - sum_test_v) / N if N > 0 else 0
                    f_N_this_run.append(f_N)

                all_runs_f_N.append(f_N_this_run)

                with open(log_filename, 'a') as f:
                    f.write(f"--- Raw Data for Run {i + 1}/{NUM_RUNS} ({label}) ---\n")
                    f.write("N,f(N)\n")
                    for n_val, fn_val in zip(N_values_run, f_N_this_run):
                        f.write(f"{n_val},{fn_val:.4f}\n")
                    f.write("\n")

        N_values = np.linspace(1, max_available, max_available).astype(int)
        f_runs = np.array(all_runs_f_N, dtype=float)  # shape (NUM_RUNS, max_available)
        f_N_results = f_runs.mean(axis=0)
        f_N_std = f_runs.std(axis=0, ddof=1) if f_runs.shape[0] > 1 else np.zeros_like(f_N_results)
        f_N_sem = f_N_std / np.sqrt(f_runs.shape[0]) if f_runs.shape[0] > 0 else np.zeros_like(f_N_results)
        t_val = float(student_t.ppf(0.975, df=max(f_runs.shape[0]-1, 1))) if f_runs.shape[0] > 1 else 0.0
        f_N_ci95 = t_val * f_N_sem

        try:
            initial_guesses = [10.0, 10.0]
            bounds = (0, np.inf)
            params, _ = curve_fit(g, N_values, f_N_results, p0=initial_guesses, bounds=bounds)
            a_fit, b_fit = params
            g_N_fitted = g(N_values, a_fit, b_fit)
            residuals = f_N_results - g_N_fitted
            ss_res = np.sum(residuals**2)
            ss_tot = np.sum((f_N_results - np.mean(f_N_results))**2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            fit_ok = True
        except RuntimeError:
            a_fit = b_fit = r_squared = None
            g_N_fitted = None
            fit_ok = False

        with open(log_filename, 'a') as f:
            f.write(f"--- Averaged and Fitted Results ({label}) ---\n")
            f.write(f"Fit Successful: {'Yes' if fit_ok else 'No'}\n")
            if fit_ok:
                f.write(f"Fitted a = {a_fit:.4f}\n")
                f.write(f"Fitted b = {b_fit:.4f}\n")
                f.write(f"R-squared = {r_squared:.4f}\n\n")
                f.write("N,f(N)_avg,f(N)_std,f(N)_ci95,g(N)_fitted\n")
                for n_val, fn_val, fsd, fci, gn_val in zip(N_values, f_N_results, f_N_std, f_N_ci95, g_N_fitted):
                    f.write(f"{n_val},{fn_val:.4f},{fsd:.4f},{fci:.4f},{gn_val:.4f}\n")
            else:
                f.write("\nN,f(N)_avg,f(N)_std,f(N)_ci95\n")
                for n_val, fn_val, fsd, fci in zip(N_values, f_N_results, f_N_std, f_N_ci95):
                    f.write(f"{n_val},{fn_val:.4f},{fsd:.4f},{fci:.4f}\n")
            f.write("\n")

        plt.plot(N_values, f_N_results, 'o', markersize=4, label=f'Empirical f(N) [{label}]')
        lower = np.maximum(0.0, f_N_results - f_N_ci95)
        upper = f_N_results + f_N_ci95
        plt.fill_between(N_values, lower, upper, alpha=0.15, linewidth=0, label=f'95% CI [{label}]')
        if fit_ok and g_N_fitted is not None:
            plt.plot(N_values, g_N_fitted, '-', linewidth=2, label=f'Fitted g(N) [{label}] (R²={r_squared:.3f})')

        fig_single = plt.figure(figsize=(10, 6))
        ax_single = fig_single.gca()
        ax_single.plot(N_values, f_N_results, 'o', markersize=4, label='Empirical f(N)')
        lower_s = np.maximum(0.0, f_N_results - f_N_ci95)
        upper_s = f_N_results + f_N_ci95
        ax_single.fill_between(N_values, lower_s, upper_s, alpha=0.15, linewidth=0, label='95% CI')
        if fit_ok and g_N_fitted is not None:
            ax_single.plot(N_values, g_N_fitted, '-', color='red', linewidth=2, label=f'Fitted g(N) (R²={r_squared:.3f})')
        ax_single.set_xlabel(r'Sample size $N$')
        ax_single.set_ylabel('Tree-size gap (nodes)')
        ax_single.grid(True, which='both', linestyle='--')
        ax_single.legend()
        single_plot_filename = os.path.join(plots_dir, f'generalization_plot_{label}.png')
        fig_single.savefig(single_plot_filename, dpi=300, bbox_inches='tight')
        fig_single.savefig(os.path.join(plots_dir, f'generalization_plot_{label}.pdf'), bbox_inches='tight')
        plt.close(fig_single)

    plt.title('Policy Generalization across Distributions')
    plt.xlabel(r'Sample size $N$')
    plt.ylabel('Tree-size gap (nodes)')
    plt.grid(True, which='both', linestyle='--')
    plt.legend()

    plot_filename = os.path.join(plots_dir, 'generalization_plot_multi.png')
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    plt.savefig(os.path.join(plots_dir, 'generalization_plot_multi.pdf'), bbox_inches='tight')
    print(f"Multi-distribution plot saved to {plot_filename}")

    with open(log_filename, 'a') as f:
        f.write("="*60 + "\nEnd of Multi-Entry\n" + "="*60 + "\n\n")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Evaluate policy generalization and fit a curve.")
    parser.add_argument('--n_samples', type=int, default=50, help='Number of instances to use for the evaluation (max 100).')
    parser.add_argument('--num_iterations', type=int, default=5, help='Number of cut application iterations per instance.')
    parser.add_argument('--cuts_per_iteration', type=int, default=3, help='Number of cuts to add in each iteration.')
    parser.add_argument('--num_runs', type=int, default=10, help='Number of random runs to average for f(N).')
    # Multi-distribution support
    parser.add_argument('--dists', type=str, default='', help='Comma-separated distributions to evaluate jointly, e.g., "10x20,15x30".')
    parser.add_argument('--data_root', type=str, default='data', help='Root folder containing per-distribution subfolders like m10_n20/train and m10_n20/test.')
    parser.add_argument('--models_root', type=str, default='data/models', help='Root folder containing per-distribution model subfolders like m10_n20/trained_mlp_policy.pth.')
    parser.add_argument('--shared_model_path', type=str, default='data/models/fixed/trained_mlp_policy.pth', help='Single model path used for ALL distributions (default: data/models/fixed/trained_mlp_policy.pth).')
    parser.add_argument('--latex', action='store_true', help='Use LaTeX rendering for text (requires a LaTeX installation).')
    args = parser.parse_args()

    # Force multi-distribution workflow only
    if not args.dists.strip():
        raise SystemExit("Please provide --dists (e.g., --dists 10x20,15x30). The single-distribution workflow is disabled.")
    run_multi_evaluation_and_plot(args)
