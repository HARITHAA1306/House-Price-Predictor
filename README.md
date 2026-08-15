# 🏠 House Price Prediction System

A full-stack Machine Learning web application that predicts house prices
in Indian Rupees (₹) from property features, built with **Flask**,
**scikit-learn**, and **SQLite**.

> ⚠ **Dataset notice:** This repo ships with a small, **synthetically
> generated** dataset (`dataset/house_data.csv`, created by
> `generate_sample_data.py`) so the full pipeline can be demonstrated
> end-to-end. The prices it produces are **not real-world estimates**
> and the model metrics below are for demonstration only. To get
> meaningful predictions, retrain on a real dataset — see
> [Using a real dataset](#using-a-real-dataset).

## Features

- Predicts house price from area, bedrooms, bathrooms, floors, parking,
  house age, and location
- Displays predicted price in ₹ with an estimated price range (based on
  the model's test-set MAE — not a false "confidence probability")
- Compares 4 regression algorithms (Linear Regression, Decision Tree,
  Random Forest, Gradient Boosting) and automatically selects the best
- Full scikit-learn `Pipeline` + `ColumnTransformer` so preprocessing
  is identical at training and prediction time
- Prediction history stored in SQLite, with search, sort, delete, and
  clear
- Dashboard with aggregate stats and a chart of predictions by location
- Responsive, card-based UI with client + server-side validation

## Project structure

```
house-price-prediction/
├── dataset/house_data.csv        # synthetic sample data
├── model/house_price_pipeline.pkl # trained pipeline (generated)
├── templates/                     # index.html, history.html, dashboard.html
├── static/css/style.css
├── static/js/script.js
├── generate_sample_data.py        # creates the sample CSV
├── train_model.py                 # trains + saves the model
├── app.py                         # Flask application
├── database.py                    # SQLite access layer
├── requirements.txt
└── .gitignore
```

## Getting started locally

```bash
# 1. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Already done in this repo, but if you delete dataset/house_data.csv)
python generate_sample_data.py

# 4. Train the model — creates model/house_price_pipeline.pkl
python train_model.py

# 5. Run the app
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

## Using a real dataset

To get meaningful predictions, replace `dataset/house_data.csv` with a
real housing dataset that has (at minimum) columns matching:
`area, bedrooms, bathrooms, floors, parking, house_age, location, price`
— rename columns in `train_model.py` if yours differ.

Good public sources:
- [Kaggle House Prices datasets](https://www.kaggle.com/datasets?search=house+price)
- [Bangalore House Price Data (Kaggle)](https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data)
- [India Housing Prices datasets on Kaggle](https://www.kaggle.com/datasets?search=india+house+price)
- Government open-data portals (e.g. data.gov.in) for regional real-estate data

After swapping the CSV, just rerun `python train_model.py`.

## Model evaluation approach

- Metrics used: **MAE**, **MSE**, **RMSE**, **R²** — not "accuracy",
  since this is a regression problem, not classification.
- All four models are trained inside the same `Pipeline` (identical
  preprocessing) and compared on a held-out test split.
- The model with the highest test-set R² is saved automatically.
- On the bundled synthetic dataset, Random Forest typically wins with
  R² ≈ 0.99 — this reflects how *learnable the synthetic formula is*,
  **not** real-world housing market accuracy. Real datasets are noisier
  and will show lower R² — that's expected and normal.

## Database

SQLite is used via plain `sqlite3` in `database.py`, with parameterized
queries and a single `get_connection()` context manager. The SQL used
(`CREATE TABLE`, `INSERT`, `SELECT ... WHERE ... ORDER BY`, `GROUP BY`)
is standard ANSI SQL, so migrating to PostgreSQL later mainly means:
1. `pip install psycopg2-binary`
2. Swap `sqlite3.connect(...)` for `psycopg2.connect(...)`
3. Change `?` placeholders to `%s`
4. Point `DATABASE_PATH`/connection string at your Postgres instance

## Deployment

### 1. requirements.txt
Already included in this repo — regenerate anytime with:
```bash
pip freeze > requirements.txt
```

### 2. Initialize Git
```bash
git init
git add .
git commit -m "Initial commit: House Price Prediction System"
```

### 3. Push to GitHub
```bash
git branch -M main
git remote add origin https://github.com/<your-username>/house-price-prediction.git
git push -u origin main
```

### 4. Environment variables
Create a `.env` file (already gitignored) for secrets, e.g.:
```
SECRET_KEY=replace-with-a-long-random-string
DATABASE_PATH=predictions.db
```
Load it with `python-dotenv` in `app.py` if you want automatic loading,
or export the variables directly on your hosting platform's dashboard.

### 5. Deploy the Flask app
The dev server (`python app.py`) is for local use only. In production,
run behind a WSGI server:
```bash
gunicorn app:app --bind 0.0.0.0:8000
```
Common hosting options: Render, Railway, PythonAnywhere, or a VPS with
Nginx as a reverse proxy in front of Gunicorn.

### 6. Configure the production server
- Set `debug=False` (already the default when run via Gunicorn, since
  `app.run(debug=True)` is only used under `if __name__ == "__main__"`)
- Set `SECRET_KEY` via environment variable, not hard-coded
- Put Nginx (or your platform's proxy) in front of Gunicorn for TLS/HTTPS

### 7. Test the live application
- Visit the deployed URL and submit a prediction
- Check `/history` shows the new record
- Check `/dashboard` stats update
- Confirm error handling by submitting an invalid value (e.g. negative area)

---

## Resume / Portfolio content

### Project description
> Designed and built a full-stack Machine Learning web application that
> predicts residential house prices from property features. Implemented
> an end-to-end scikit-learn pipeline (imputation, one-hot encoding,
> model training) wrapped in a Flask backend with a SQLite-backed
> prediction history and analytics dashboard, and a responsive
> vanilla-JS frontend.

### Resume bullet points
- Built a Flask + scikit-learn web app that trains, compares, and
  serves 4 regression models (Linear Regression, Decision Tree, Random
  Forest, Gradient Boosting) for house price prediction, selecting the
  best model by R²/MAE/RMSE.
- Designed a single scikit-learn `Pipeline` with `ColumnTransformer` to
  guarantee identical preprocessing (missing-value imputation,
  categorical encoding) between training and live inference.
- Implemented a SQLite-backed prediction history system with search,
  sort, delete, and clear functionality, exposed via Flask REST-style
  endpoints.
- Built a responsive, card-based UI with client- and server-side input
  validation, async prediction requests, and a Chart.js analytics
  dashboard.
- Structured the codebase for production readiness: separated ML
  training from the web app, environment-based secrets, and a
  deployment guide using Gunicorn.

### Technologies used
Python, Flask, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn,
Joblib, SQLite, HTML5, CSS3, JavaScript, Chart.js, Git/GitHub, Gunicorn

### Key ML concepts demonstrated
Data cleaning & preprocessing, missing-value imputation, categorical
encoding, train/test split, multi-model comparison, regression
evaluation metrics (MAE, MSE, RMSE, R²), pipeline/`ColumnTransformer`
design, model persistence with Joblib, avoiding train/serve skew.

### Suggested GitHub repository name
`house-price-prediction-flask-ml`

### Suggested screenshots for the README
1. Prediction page with a filled form and result card showing the ₹ price
2. Model comparison table output from `train_model.py`
3. Correlation heatmap from `eda_plots/`
4. Actual vs Predicted scatter plot from `eda_plots/`
5. History page with a few sample predictions
6. Dashboard page with stat cards and the location chart

### Suggested LinkedIn project title
**House Price Prediction System — Full-Stack ML Web App (Flask + scikit-learn)**
