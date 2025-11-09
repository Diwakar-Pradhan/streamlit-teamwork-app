# Teamwork preference predictor (Streamlit app)

This repository contains a Streamlit app (`ml.py`) that collects user inputs and predicts whether a user prefers working solo or in groups using a small ML pipeline.

## Quick local run
1. Create and activate a virtualenv (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

2. Run the app:

```powershell
streamlit run ml.py
```

Open the URL printed by Streamlit (usually http://localhost:8501).

## Deploying to Streamlit Community Cloud (recommended)
1. Create a GitHub repository and push this project (all files including `ml.py`, `requirements.txt`, `README.md`).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "New app", choose your repository, branch and the path to `ml.py`.
4. Deploy. Streamlit Cloud will install packages from `requirements.txt` and launch the app.

Notes:
- If your repo uses a different filename or needs extra environment variables, set them in the Streamlit app settings.

## Deploying with Docker (alternative)
Build and run locally:

```powershell
docker build -t teamwork-predictor:latest .
docker run -p 8501:8501 teamwork-predictor:latest
```

Or push the image to a container registry and deploy to Cloud Run / Azure Container Instances / AWS ECS.

## Optional: Deploy to other PaaS
- Heroku (legacy): use the `Procfile` and ensure `requirements.txt` is present. Note Heroku may require additional setup.

## Files added for deployment
- `requirements.txt` — Python dependencies
- `Dockerfile` — optional containerization
- `Procfile` — for Heroku-like platforms
- `.gitignore` — ignore local/virtualenv files
- `README.md` — this guide

If you want, I can:
- Create a Git repo locally and show the exact git commands to push to GitHub.
- Build and test the Docker image here (if Docker is available on your machine).
- Generate a GitHub Actions workflow to auto-deploy to Streamlit or a cloud provider when pushing to `main`.
