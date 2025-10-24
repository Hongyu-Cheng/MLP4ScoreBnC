# MLP for Score-Based Branch-and-Cut Policies

This project provides an empirical validation for the suggested theoretical generalization error convergence rate of a learned score-based Branch-and-Cut policy.

### Quickstart

1.  **Generate Datasets & Training Labels**:

    ```bash
    python generate_datasets.py --dists 10x20,15x30 --data_root data --num_train 100 --num_test 100 --overwrite --build_mlp_data --mlp_max_instances_per_dist 100 --mlp_cuts_per_instance -1 --mlp_out_path data/training_data.npz
    ```

2.  **Train the MLP Policy**:

    ```bash
    python train_mlp.py --data_path data/training_data.npz --model_path data/models/fixed/trained_mlp_policy.pth
    ```

3.  **Run Evaluation**:

    ```bash
    python test.py --dists 10x20,15x30 --data_root data --models_root data/models --shared_model_path data/models/fixed/trained_mlp_policy.pth --n_samples 100 --num_iterations 1 --cuts_per_iteration 10 --num_runs 30
    ```