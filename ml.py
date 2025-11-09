import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
	accuracy_score, f1_score, balanced_accuracy_score,
	classification_report, confusion_matrix
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style="whitegrid")

st.markdown(
	"<div style='text-align:center'><h1>Teamwork preference predictor</h1></div>",
	unsafe_allow_html=True,
)

# Put interactive controls back on the main page (user preference)
st.header("Inputs & Data")

# --- UI inputs (main page) ---
intro_extro = st.slider(
	"Introversion — Extraversion",
	min_value=1,
	max_value=5,
	value=3,
	step=1,
	help="1 = Introversion, 5 = Extraversion",
)

risk_taking = st.slider(
	"Risk-taking",
	min_value=1,
	max_value=5,
	value=3,
	step=1,
	help="1 = low risk-taking, 5 = high risk-taking",
)

# Weekly hobby hours (0-40). Assumption: this is hours per week (0-40).
hobby_hours = st.slider(
	"Weekly hobby hours",
	min_value=0,
	max_value=40,
	value=5,
	step=1,
	help="Number of hours per week spent on hobbies (0–40)",
)

st.markdown("---")

DEFAULT_CSV = "Data Collection for ML mini project (Responses) - Form Responses 1.csv"

# If True, the app will display the opposite label from what the model predicts
# (this was requested earlier to compensate for an inverted training label mapping).
# Set to False to show the model's native labels/probabilities.

INVERT_DISPLAY = True

# --- Dataset uploader (optional) ---
uploaded_file = st.file_uploader(
	"Upload a CSV dataset to train the model (optional)",
	type=["csv"],
	help="If provided, this dataset will be used to train the model instead of the default CSV in the app folder.",
)


@st.cache_data
def load_csv(path):
	try:
		df = pd.read_csv(path)
		return df
	except Exception:
		return None


def process_and_train(df):
	# Use the same column mapping as provided
	relevant_cols = {
		"  Introversion extraversion  ": "introversion_extraversion",
		"  Risk taking  ": "risk_taking",
		"Club top1  ": "club_top1",
		"Weekly_hobby_hours   \nprovide values integer between between 0-40": "weekly_hobby_hours",
		"  Teamwork preference  \n  Like: ( 1=Prefer Solo, 5=Prefer Teams)  ": "teamwork_preference"
	}

	# Select and rename columns that exist in the uploaded dataset
	available = [c for c in relevant_cols.keys() if c in df.columns]
	if not available:
		raise ValueError("Uploaded dataset doesn't contain expected columns.")

	df_small = df[available].rename(columns={k: relevant_cols[k] for k in available})

	# Convert to numeric where applicable
	for col in ["introversion_extraversion", "risk_taking", "weekly_hobby_hours", "teamwork_preference"]:
		if col in df_small.columns:
			df_small[col] = pd.to_numeric(df_small[col], errors="coerce")

	# Create binary target (drop neutral)
	if "teamwork_preference" not in df_small.columns:
		raise ValueError("teamwork_preference column required for training")

	df_small["target"] = df_small["teamwork_preference"].map(
		lambda x: "solo" if x in [1, 2] else ("group" if x in [4, 5] else None)
	)
	df_small = df_small.dropna(subset=["target"])

	# Encode club_top1 (fill missing with 'UNKNOWN')
	df_small["club_top1"] = df_small.get("club_top1", pd.Series(["UNKNOWN"] * len(df_small))).fillna("UNKNOWN").astype(str)
	le = LabelEncoder()
	df_small["club_top1_encoded"] = le.fit_transform(df_small["club_top1"])

	# Feature engineering
	df_small["hobby_intensity"] = df_small["weekly_hobby_hours"] / 40.0
	# avoid division by zero
	df_small["risk_intro_ratio"] = df_small["risk_taking"] / df_small["introversion_extraversion"].replace(0, 1)

	feature_cols = [
		"introversion_extraversion", "risk_taking", "club_top1_encoded", "weekly_hobby_hours",
		"hobby_intensity", "risk_intro_ratio"
	]
	X = df_small[feature_cols]
	y = df_small["target"]

	# Train/test split
	X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

	# Pipeline components
	imputer = SimpleImputer(strategy="median")
	scaler = StandardScaler()

	X_train_imputed = imputer.fit_transform(X_train)
	X_test_imputed = imputer.transform(X_test)

	X_train_scaled = scaler.fit_transform(X_train_imputed)
	X_test_scaled = scaler.transform(X_test_imputed)

	model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
	model.fit(X_train_scaled, y_train)

	# Evaluate
	y_pred = model.predict(X_test_scaled)

	# Permutation importance (model-agnostic, better for mixed features)
	try:
		perm = permutation_importance(model, X_test_scaled, y_test, n_repeats=10, random_state=42, scoring='balanced_accuracy')
		fi_perm = pd.DataFrame({
			'feature': feature_cols,
			'importance': perm.importances_mean
		}).sort_values('importance', ascending=True)
	except Exception:
		fi_perm = None
	metrics = {
		"accuracy": accuracy_score(y_test, y_pred),
		"balanced_accuracy": balanced_accuracy_score(y_test, y_pred),
		"f1_group": f1_score(y_test, y_pred, pos_label="group"),
		"classification_report": classification_report(y_test, y_pred, output_dict=True),
		"confusion_matrix": confusion_matrix(y_test, y_pred),
		"perm_feature_importances": fi_perm,
	}

	trained = {
		"model": model,
		"imputer": imputer,
		"scaler": scaler,
		"label_encoder": le,
		"feature_cols": feature_cols,
		"metrics": metrics
	}
	return trained


# Training flow:
# - If user uploads a file, show preview and only train when they click the Train button.
# - If no upload, fall back to DEFAULT_CSV and train immediately.
trained = None

# Training flow:
# - If user uploads a file, show preview and only train when they click the Train button.
# - If no upload, fall back to DEFAULT_CSV and train immediately.
if uploaded_file is not None:
	# parse upload once and keep in session_state
	if "uploaded_df" not in st.session_state:
		try:
			st.session_state.uploaded_df = pd.read_csv(uploaded_file)
		except Exception as e:
			st.error(f"Failed to read uploaded file: {e}")
			st.session_state.uploaded_df = None

	if st.session_state.get("uploaded_df") is not None:
		st.info("Preview of uploaded dataset (first 5 rows):")
		st.dataframe(st.session_state.uploaded_df.head())
		if st.button("Train on uploaded dataset"):
			with st.spinner("Training on uploaded dataset..."):
				try:
					trained_result = process_and_train(st.session_state.uploaded_df)
					# persist trained model in session_state so prediction runs use it
					st.session_state.trained = trained_result
					st.success("Training on uploaded dataset complete.")
				except Exception as e:
					st.error(f"Training failed on uploaded dataset: {e}")
	else:
		st.info("Upload a CSV file to enable training on your data.")
else:
	# No uploaded file: try default CSV
	df = load_csv(DEFAULT_CSV)
	if df is None:
		st.info("Default dataset not found in app folder. Place the CSV named:")
		st.code(DEFAULT_CSV)
		st.info("in the app folder to enable model metric display, or upload a CSV above.")
	else:
		with st.spinner("Training on default dataset..."):
			try:
				trained_result = process_and_train(df)
				st.session_state.trained = trained_result
			except Exception as e:
				st.error(f"Training failed: {e}")

trained = st.session_state.get('trained', None)
if trained is None:
	st.warning("Model metrics are not available. Train a model first (upload + Train, or ensure default CSV is present).")
else:
	st.subheader("Model metrics")
	# display compact metric cards
	m1, m2, m3 = st.columns(3)
	try:
		m1.metric("Accuracy", f"{trained['metrics']['accuracy']:.3f}")
		m2.metric("Balanced Acc", f"{trained['metrics']['balanced_accuracy']:.3f}")
		m3.metric("F1 (group)", f"{trained['metrics']['f1_group']:.3f}")
	except Exception:
		# fallback to textual display if metrics missing
		st.write(f"Accuracy: {trained['metrics'].get('accuracy', 'N/A')}")
		st.write(f"Balanced accuracy: {trained['metrics'].get('balanced_accuracy', 'N/A')}")
		st.write(f"F1 (group): {trained['metrics'].get('f1_group', 'N/A')}")

	# (Confusion matrix removed per user request)

	# Sensitivity/feature-effect graphs are rendered after the user makes a prediction (see Predict block)
	st.info("Sensitivity and effect visuals will appear after you make a prediction below.")

	# (Feature importance plot removed per user request)

	# Prediction UI
	st.markdown("---")
	st.subheader("Make a prediction")
	st.write("Set the inputs above (Introversion/Extraversion, Risk-taking, Weekly hobby hours) and select Club top1.")

	le = trained["label_encoder"]
	classes = list(le.classes_)
	if classes:
		club_choice = st.selectbox("Select Club", options=["(unknown)"] + classes)

	if st.button("Predict"):
		if trained is None:
			st.error("Model not trained — metrics not available.")
		else:
			# Build feature vector
			feat = {}
			feat["introversion_extraversion"] = intro_extro
			feat["risk_taking"] = risk_taking
			feat["weekly_hobby_hours"] = hobby_hours
			feat["hobby_intensity"] = hobby_hours / 40.0
			feat["risk_intro_ratio"] = risk_taking / (intro_extro if intro_extro != 0 else 1)

			# Encode club
			if club_choice in classes:
				club_encoded = int(np.where(np.array(classes) == club_choice)[0][0])
			else:
				club_encoded = -1
			feat["club_top1_encoded"] = club_encoded

			X_pred = pd.DataFrame([feat], columns=trained["feature_cols"])  # ensure column order

			# Apply imputer and scaler
			X_pred_imputed = trained["imputer"].transform(X_pred)
			X_pred_scaled = trained["scaler"].transform(X_pred_imputed)

			pred = trained["model"].predict(X_pred_scaled)[0]
			proba = trained["model"].predict_proba(X_pred_scaled)[0]

			# Invert outcome: if model predicts 'solo', show 'group' and vice versa.
			if pred == "solo":
				display_pred = "group"
			elif pred == "group":
				display_pred = "solo"
			else:
				display_pred = pred

			# Map class indices to ensure probabilities are swapped correctly
			try:
				cls = list(trained["model"].classes_)
			except Exception:
				cls = None

			# Prepare display probabilities depending on INVERT_DISPLAY
			if cls and set(["solo", "group"]).issubset(set(cls)):
				idx_solo = cls.index("solo")
				idx_group = cls.index("group")
				p_solo_model = float(proba[idx_solo])
				p_group_model = float(proba[idx_group])
				if INVERT_DISPLAY:
					# show opposite label/probabilities
					proba_swapped = [p_group_model, p_solo_model]
					if pred == "solo":
						display_pred = "group"
					elif pred == "group":
						display_pred = "solo"
				else:
					proba_swapped = [p_solo_model, p_group_model]
			else:
				# Fallback: use raw probabilities
				proba_swapped = proba.tolist()

			col1, col2 = st.columns([1, 1])
			with col1:
				st.metric("Predicted preference", display_pred)
				st.write("Probability (solo, group):", proba_swapped)
			with col2:
				# Donut chart for percentages
				try:
					vals = [float(proba_swapped[0]), float(proba_swapped[1])]
					labels = ['solo', 'group']
					colors = ['#4c72b0', '#dd8452']
					fig4, ax4 = plt.subplots(figsize=(2.2, 2.2), dpi=120)
					wedges, texts = ax4.pie(vals, colors=colors, startangle=90, wedgeprops=dict(width=0.5))
					ax4.legend(wedges, [f"{l}: {v*100:.1f}%" for l, v in zip(labels, vals)], loc='center', fontsize=8)
					ax4.set_title('Predicted %', fontsize=9)
					plt.tight_layout()
					st.pyplot(fig4)
				except Exception:
					pass

			# Render sensitivity/effect graphs full-width below the prediction (not under the donut)
			try:
				model = trained['model']
				imputer = trained['imputer']
				scaler = trained['scaler']
				feat_cols = trained['feature_cols']
				# baseline values from UI
				base_intro = int(intro_extro)
				base_risk = int(risk_taking)
				base_hobby = int(hobby_hours)
				club_baseline = 0

				def model_probs_for_rows(rows):
					df_rows = pd.DataFrame(rows, columns=feat_cols)
					r = imputer.transform(df_rows)
					s = scaler.transform(r)
					probas = model.predict_proba(s)
					cls = list(model.classes_)
					try:
						idx_solo = cls.index('solo')
					except ValueError:
						idx_solo = None
					try:
						idx_group = cls.index('group')
					except ValueError:
						idx_group = None
					if idx_solo is not None and idx_group is not None:
						p_solo = probas[:, idx_solo]
						p_group = probas[:, idx_group]
					elif probas.shape[1] == 1:
						p_group = probas[:, 0]
						p_solo = 1.0 - p_group
					else:
						p_solo = probas[:, 0]
						p_group = probas[:, 1] if probas.shape[1] > 1 else (1.0 - p_solo)
					return p_solo, p_group

				intro_vals = np.arange(1, 6)
				rows_intro = [[v, base_risk, club_baseline, base_hobby, base_hobby/40.0, base_risk/(v if v!=0 else 1)] for v in intro_vals]
				p_solo_intro, p_group_intro = model_probs_for_rows(rows_intro)

				risk_vals = np.arange(1, 6)
				rows_risk = [[base_intro, v, club_baseline, base_hobby, base_hobby/40.0, v/(base_intro if base_intro!=0 else 1)] for v in risk_vals]
				p_solo_risk, p_group_risk = model_probs_for_rows(rows_risk)

				hobby_vals = np.arange(0, 41, 4)
				rows_hobby = [[base_intro, base_risk, club_baseline, v, v/40.0, base_risk/(base_intro if base_intro!=0 else 1)] for v in hobby_vals]
				p_solo_hobby, p_group_hobby = model_probs_for_rows(rows_hobby)

				if INVERT_DISPLAY:
					disp_group_intro = p_solo_intro
					disp_solo_intro = p_group_intro
					disp_group_risk = p_solo_risk
					disp_solo_risk = p_group_risk
					disp_group_hobby = p_solo_hobby
					disp_solo_hobby = p_group_hobby
				else:
					disp_group_intro = p_group_intro
					disp_solo_intro = p_solo_intro
					disp_group_risk = p_group_risk
					disp_solo_risk = p_solo_risk
					disp_group_hobby = p_group_hobby
					disp_solo_hobby = p_solo_hobby

				# Render three plots in a single horizontal row (side-by-side)
				cols_plots = st.columns(3)
				width = 0.35
				# Intro/Extraversion effect (left)
				with cols_plots[0]:
					figa, axa = plt.subplots(figsize=(6.5, 3.5), dpi=120)
					x = np.arange(len(intro_vals))
					axa.bar(x - width/2, disp_solo_intro * 100, width, label='solo', color='#4c72b0', edgecolor='black')
					axa.bar(x + width/2, disp_group_intro * 100, width, label='group', color='#dd8452', edgecolor='black')
					axa.set_ylim(0, 100)
					axa.set_xticks(x)
					axa.set_xticklabels(intro_vals)
					axa.set_title('Intro/Extraversion effect')
					axa.legend(fontsize=9)
					st.pyplot(figa)

				# Risk-taking effect (center)
				with cols_plots[1]:
					figb, axb = plt.subplots(figsize=(6.5, 3.5), dpi=120)
					x = np.arange(len(risk_vals))
					axb.bar(x - width/2, disp_solo_risk * 100, width, label='solo', color='#4c72b0', edgecolor='black')
					axb.bar(x + width/2, disp_group_risk * 100, width, label='group', color='#dd8452', edgecolor='black')
					axb.set_ylim(0, 100)
					axb.set_xticks(x)
					axb.set_xticklabels(risk_vals)
					axb.set_title('Risk-taking effect')
					axb.legend(fontsize=9)
					st.pyplot(figb)

				# Hobby hours effect (right)
				with cols_plots[2]:
					figc, axc = plt.subplots(figsize=(6.5, 3.5), dpi=120)
					x = np.arange(len(hobby_vals))
					axc.bar(x - width/2, disp_solo_hobby * 100, width, label='solo', color='#4c72b0', edgecolor='black')
					axc.bar(x + width/2, disp_group_hobby * 100, width, label='group', color='#dd8452', edgecolor='black')
					axc.set_ylim(0, 100)
					axc.set_xticks(x)
					axc.set_xticklabels(hobby_vals)
					axc.set_title('Hobby hours effect')
					axc.legend(fontsize=9)
					st.pyplot(figc)

				# Effect size summary below plots
				eff_intro = (disp_group_intro.max() - disp_group_intro.min()) * 100
				eff_risk = (disp_group_risk.max() - disp_group_risk.min()) * 100
				eff_hobby = (disp_group_hobby.max() - disp_group_hobby.min()) * 100
				effects_df = pd.DataFrame({'feature': ['Intro/Extraversion', 'Risk-taking', 'Weekly hobby hours'], 'delta_pct': [eff_intro, eff_risk, eff_hobby]}).sort_values('delta_pct')
				for feat, v in zip(effects_df['feature'], effects_df['delta_pct']):
					st.write(f"- {feat}: {v:.1f} percentage points")

			except Exception as e:
				st.write(f"Could not compute sensitivity plots after prediction: {e}")