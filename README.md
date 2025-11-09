# Teamwork preference predictor

A Streamlit app that predicts whether a user prefers working solo or in groups based on personality inputs.

## Quick local run

```powershell
# Create and activate virtualenv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install -r requirements.txt

# Run app
streamlit run ml.py
```

## Deploy to Streamlit Cloud

1. Create a GitHub repository
   - Go to github.com and create a new repository
   - Copy the repository URL (ends in .git)

2. Push this project to GitHub:
```powershell
# In your app folder
git init
git add --all
git commit -m "Initial commit: Streamlit app"
git branch -M main
git remote add origin YOUR_REPO_URL
git push -u origin main
```

3. Deploy on Streamlit Cloud
   - Go to https://share.streamlit.io
   - Sign in with GitHub
   - Click "New app"
   - Select your repository, branch (main), and file path (ml.py)
   - Click Deploy

The app will be live at share.streamlit.io/your-username/your-repo-name
