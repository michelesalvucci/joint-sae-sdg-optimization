import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample

from entity.configuration_set import ConfigurationSet

def evaluate_models(X, y, k=5, n_bootstrap=1000, random_state=42):
	scaler = StandardScaler()
	X_scaled = scaler.fit_transform(X)

	# Linear Regression
	lr = LinearRegression()
	rf = RandomForestRegressor(random_state=random_state)
	kf = KFold(n_splits=k, shuffle=True, random_state=random_state)

	lr_r2 = []
	lr_rmse = []
	rf_r2 = []
	rf_rmse = []

	for train_idx, test_idx in kf.split(X_scaled):
		X_train, X_test = X_scaled[train_idx], X_scaled[test_idx]
		y_train, y_test = y[train_idx], y[test_idx]

		lr.fit(X_train, y_train)
		y_pred_lr = lr.predict(X_test)
		lr_r2.append(r2_score(y_test, y_pred_lr))
		lr_rmse.append(np.sqrt(mean_squared_error(y_test, y_pred_lr)))

		rf.fit(X_train, y_train)
		y_pred_rf = rf.predict(X_test)
		rf_r2.append(r2_score(y_test, y_pred_rf))
		rf_rmse.append(np.sqrt(mean_squared_error(y_test, y_pred_rf)))

	lr_r2 = np.array(lr_r2)
	rf_r2 = np.array(rf_r2)
	lr_rmse = np.array(lr_rmse)
	rf_rmse = np.array(rf_rmse)

	# Bootstrap ΔR²
	delta_r2 = rf_r2 - lr_r2
	bootstraps = []
	for _ in range(n_bootstrap):
		sample = resample(delta_r2, random_state=random_state)
		bootstraps.append(np.mean(sample))
	bootstraps = np.array(bootstraps)
	ci_low, ci_high = np.percentile(bootstraps, [2.5, 97.5])

	print("Linear Regression: mean R² = {:.3f}, mean RMSE = {:.3f}".format(np.mean(lr_r2), np.mean(lr_rmse)))
	print("Random Forest:     mean R² = {:.3f}, mean RMSE = {:.3f}".format(np.mean(rf_r2), np.mean(rf_rmse)))
	print("ΔR² (RF - LR): mean = {:.3f}, 95% CI = [{:.3f}, {:.3f}]".format(np.mean(delta_r2), ci_low, ci_high))
	if np.mean(delta_r2) >= 0.15 and ci_low > 0:
		print("Strong evidence of non-linearity (global coupling)")
	else:
		print("No strong evidence of non-linearity")

def main():

	# Load data from CSV
	csv_path = "prototype_data.csv"  # Update with your actual CSV filename
	df = pd.read_csv(csv_path)

	# Feature columns (excluding Storage and Storage perf.)
	feature_cols = [
		"Steps", "GS", "Res", "Sched", "CCS", "Nr. imgs", "Instance", "Pricing", "Compute"
	]
	target_cols = ["Cost", "Runtime", "Accuracy"]

	# Drop rows with missing targets
	df = df.dropna(subset=target_cols)

	X_raw = df[feature_cols].values
	Y = df[target_cols].values

	# Define min/max or valid values for each feature
	feature_ranges = {
		"Steps": (min(ConfigurationSet._num_inference_steps_values), max(ConfigurationSet._num_inference_steps_values)),
		"GS": (min(ConfigurationSet._guidance_scale_values), max(ConfigurationSet._guidance_scale_values)),
		"Res": (min(ConfigurationSet._resolution_values), max(ConfigurationSet._resolution_values)),
		"Sched": (min(ConfigurationSet._scheduler_values), max(ConfigurationSet._scheduler_values)),
		"CCS": (min(ConfigurationSet._controlnet_conditioning_scale_values), max(ConfigurationSet._controlnet_conditioning_scale_values)),
		"Nr. imgs": (min(ConfigurationSet._num_generated_images_values), max(ConfigurationSet._num_generated_images_values)),
		"Instance": (min(ConfigurationSet._instance_type_values), max(ConfigurationSet._instance_type_values)),
		"Pricing": (min(ConfigurationSet._pricing_strategy_values), max(ConfigurationSet._pricing_strategy_values)),
		"Compute": (min(ConfigurationSet._compute_values), max(ConfigurationSet._compute_values)),
	}

	# Scale each column to [0, 1] based on its range
	X_scaled = np.zeros_like(X_raw, dtype=float)
	for i, col in enumerate(feature_cols):
		min_val, max_val = feature_ranges[col]
		X_scaled[:, i] = (X_raw[:, i] - min_val) / (max_val - min_val)

	# Run model comparison and feature importance for each target
	for i, target in enumerate(target_cols):
		print(f"\n=== Predicting {target} ===")
		y = Y[:, i]
		evaluate_models(X_scaled, y, k=5, n_bootstrap=1000)

		# Feature importance (Random Forest)
		rf = RandomForestRegressor(random_state=42)
		rf.fit(X_scaled, y)
		importances = rf.feature_importances_
		print("Feature importances (Random Forest):")
		for col, imp in zip(feature_cols, importances):
			print(f"  {col}: {imp:.3f}")

if __name__ == "__main__":
	main()
