
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. LOAD DATASETS
# ============================================================

train_data = pd.read_csv(
    '/data/u1.base',
    sep='\t',
    header=None,
    names=['user_id', 'movie_id', 'rating', 'timestamp']
)

test_data = pd.read_csv(
    '/data/u1.test',
    sep='\t',
    header=None,
    names=['user_id', 'movie_id', 'rating', 'timestamp']
)


# ============================================================
# 2. SPLIT TRAINING DATA INTO TRAINING AND VALIDATION
# ============================================================

validation_data = train_data.sample(
    frac=0.2,
    random_state=42
)

training_data = train_data.drop(
    validation_data.index
).copy()


# ============================================================
# 3. CREATE USER AND MOVIE COLLECTIONS
# ============================================================

user_ids = training_data['user_id'].unique()
movie_ids = training_data['movie_id'].unique()

user_to_idx = {
    user_id: idx
    for idx, user_id in enumerate(user_ids)
}

movie_to_idx = {
    movie_id: idx
    for idx, movie_id in enumerate(movie_ids)
}

n_users = len(user_ids)
n_movies = len(movie_ids)


# ============================================================
# 4. GROUP RATINGS BY USER AND MOVIE
# ============================================================

user_groups = training_data.groupby('user_id')
movie_groups = training_data.groupby('movie_id')


# ============================================================
# 5. CALCULATE MOVIE-MEAN BASELINE
# ============================================================

movie_means = training_data.groupby('movie_id')['rating'].mean()

overall_mean = training_data['rating'].mean()

baseline_predictions = (
    validation_data['movie_id']
    .map(movie_means)
    .fillna(overall_mean)
)

baseline_rmse = np.sqrt(
    np.mean(
        (validation_data['rating'] - baseline_predictions)**2
    )
)


# ============================================================
# 6. SET ALS HYPERPARAMETERS
# ============================================================

d = 2
reg_lambda = 2

identity_matrix = np.eye(d)

rng = np.random.default_rng(42)


# ============================================================
# 7. INITIALISE FACTOR MATRICES
# ============================================================

P = rng.normal(
    loc=0.0,
    scale=0.1,
    size=(n_users, d)
)

Q = rng.normal(
    loc=0.0,
    scale=0.1,
    size=(n_movies, d)
)


# ============================================================
# 8. UPDATE USER FACTORS
# ============================================================

def update_user_factors(P, Q):

    for user_id, group in user_groups:

        user_idx = user_to_idx[user_id]

        movie_indices = (
            group['movie_id']
            .map(movie_to_idx)
            .to_numpy(dtype=int)
        )

        ratings = group['rating'].to_numpy(dtype=float)

        Q_u = Q[movie_indices]

        A = Q_u.T @ Q_u + reg_lambda * identity_matrix

        b = Q_u.T @ ratings

        P[user_idx] = np.linalg.solve(A, b)

    return P


# ============================================================
# 9. UPDATE MOVIE FACTORS
# ============================================================

def update_movie_factors(P, Q):

    for movie_id, group in movie_groups:

        movie_idx = movie_to_idx[movie_id]

        user_indices = (
            group['user_id']
            .map(user_to_idx)
            .to_numpy(dtype=int)
        )

        ratings = group['rating'].to_numpy(dtype=float)

        P_i = P[user_indices]

        A = P_i.T @ P_i + reg_lambda * identity_matrix

        b = P_i.T @ ratings

        Q[movie_idx] = np.linalg.solve(A, b)

    return Q


# ============================================================
# 10. DEFINE ALS OBJECTIVE FUNCTION
# ============================================================

train_user_indices = (
    training_data['user_id']
    .map(user_to_idx)
    .to_numpy(dtype=int)
)

train_movie_indices = (
    training_data['movie_id']
    .map(movie_to_idx)
    .to_numpy(dtype=int)
)

train_ratings = training_data['rating'].to_numpy(dtype=float)


def calculate_objective(P, Q):

    predicted_ratings = np.sum(
        P[train_user_indices] * Q[train_movie_indices],
        axis=1
    )

    squared_error = np.sum(
        (train_ratings - predicted_ratings)**2
    )

    regularization = reg_lambda * (
        np.sum(P**2) + np.sum(Q**2)
    )

    return squared_error + regularization


# ============================================================
# 11. TRAIN ALS AND TRACK CONVERGENCE
# ============================================================

max_iterations = 500
tolerance = 1e-4

initial_objective = calculate_objective(P, Q)

objective_history = [initial_objective]

previous_sweep_objective = initial_objective

converged = False

for iteration in range(max_iterations):

    # User half-sweep
    P = update_user_factors(P, Q)

    user_objective = calculate_objective(P, Q)

    objective_history.append(user_objective)

    # Movie half-sweep
    Q = update_movie_factors(P, Q)

    movie_objective = calculate_objective(P, Q)

    objective_history.append(movie_objective)

    # Relative improvement
    relative_improvement = (
        previous_sweep_objective - movie_objective
    ) / abs(previous_sweep_objective)

    if (iteration + 1) % 10 == 0:
        print(
            f"Iteration {iteration + 1}: "
            f"User objective = {user_objective:.2f}, "
            f"Movie objective = {movie_objective:.2f}, "
            f"Improvement = {relative_improvement:.6f}"
        )

    previous_sweep_objective = movie_objective

    if 0 <= relative_improvement < tolerance:

        converged = True
        print("Convergence reached!")
        break


# Save trained factors
P_d2_reg01 = P.copy()
Q_d2_reg01 = Q.copy()

monotonicity_verified = np.all(
    np.diff(objective_history) <= 1e-8
)

print("\nALS TRAINING SUMMARY")
print("Latent dimensions:", d)
print("Regularisation:", reg_lambda)
print("Iterations:", iteration + 1)
print("Converged:", converged)
print("Monotonicity verified:", monotonicity_verified)
print("Final objective:", movie_objective)


# ============================================================
# 12. PLOT OBJECTIVE CONVERGENCE
# ============================================================

plt.figure(figsize=(9, 5))

plt.plot(objective_history)

plt.xlabel("Half-sweep checkpoint")
plt.ylabel("Objective function")
plt.title("ALS Objective Convergence")

plt.grid(True)
plt.show()


# ============================================================
# 13. DEFINE REUSABLE PREDICTION FUNCTION
# ============================================================

def make_predictions(data, P, Q):

    user_indices = data['user_id'].map(user_to_idx)

    movie_indices = data['movie_id'].map(movie_to_idx)

    valid_mask = (
        user_indices.notna() &
        movie_indices.notna()
    )

    # Movie-mean fallback
    fallback_predictions = (
        data['movie_id']
        .map(movie_means)
        .fillna(overall_mean)
    )

    predictions = fallback_predictions.copy()

    # Extract valid indices
    valid_users = (
        user_indices[valid_mask]
        .astype(int)
        .to_numpy()
    )

    valid_movies = (
        movie_indices[valid_mask]
        .astype(int)
        .to_numpy()
    )

    # Calculate ALS predictions
    if valid_mask.any():

        valid_als_predictions = np.sum(
            P[valid_users] * Q[valid_movies],
            axis=1
        )

        predictions.loc[valid_mask] = valid_als_predictions

    return predictions, fallback_predictions, valid_mask


# ============================================================
# 14. EVALUATE ON VALIDATION DATA
# ============================================================

validation_predictions, validation_baseline, validation_mask = (
    make_predictions(
        validation_data,
        P_d2_reg01,
        Q_d2_reg01
    )
)

validation_raw_rmse = np.sqrt(
    np.mean(
        (validation_data['rating'] - validation_predictions)**2
    )
)

validation_clipped_predictions = validation_predictions.clip(
    lower=1,
    upper=5
)

validation_clipped_rmse = np.sqrt(
    np.mean(
        (validation_data['rating'] -
         validation_clipped_predictions)**2
    )
)

validation_baseline_rmse = np.sqrt(
    np.mean(
        (validation_data['rating'] - validation_baseline)**2
    )
)

validation_improvement = (
    (validation_baseline_rmse - validation_clipped_rmse)
    / validation_baseline_rmse
) * 100

print("\n========== VALIDATION RESULTS ==========")

print("Validation observations:", len(validation_data))

print("ALS predictions:", validation_mask.sum())

print("Fallback predictions:", (~validation_mask).sum())

print("Baseline RMSE:", validation_baseline_rmse)

print("Raw ALS RMSE:", validation_raw_rmse)

print("Clipped ALS RMSE:", validation_clipped_rmse)

print(f"Improvement: {validation_improvement:.2f}%")


# ============================================================
# 15. EVALUATE ON UNTOUCHED u1.test
# ============================================================

test_predictions, test_baseline, test_mask = (
    make_predictions(
        test_data,
        P_d2_reg01,
        Q_d2_reg01
    )
)

test_raw_rmse = np.sqrt(
    np.mean(
        (test_data['rating'] - test_predictions)**2
    )
)

test_clipped_predictions = test_predictions.clip(
    lower=1,
    upper=5
)

test_clipped_rmse = np.sqrt(
    np.mean(
        (test_data['rating'] - test_clipped_predictions)**2
    )
)

test_baseline_rmse = np.sqrt(
    np.mean(
        (test_data['rating'] - test_baseline)**2
    )
)

test_improvement = (
    (test_baseline_rmse - test_clipped_rmse)
    / test_baseline_rmse
) * 100

print("\n========== FINAL TEST RESULTS ==========")

print("Test observations:", len(test_data))

print("ALS predictions:", test_mask.sum())

print("Fallback predictions:", (~test_mask).sum())

print("Baseline Test RMSE:", test_baseline_rmse)

print("Raw ALS Test RMSE:", test_raw_rmse)

print("Clipped ALS Test RMSE:", test_clipped_rmse)

print(f"Improvement over baseline: {test_improvement:.2f}%")


# ============================================================
# 16. SAVE EXPERIMENT RESULTS
# ============================================================

final_results = {
    "d": d,
    "lambda": reg_lambda,
    "iterations": iteration + 1,
    "converged": converged,
    "monotonicity_verified": monotonicity_verified,
    "validation_baseline_RMSE": validation_baseline_rmse,
    "validation_raw_RMSE": validation_raw_rmse,
    "validation_clipped_RMSE": validation_clipped_rmse,
    "test_baseline_RMSE": test_baseline_rmse,
    "test_raw_RMSE": test_raw_rmse,
    "test_clipped_RMSE": test_clipped_rmse
}

print("\nFINAL EXPERIMENT RECORD")
print(final_results)
