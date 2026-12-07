# Coaching Explorer

A Streamlit app for exploring a fictional Ahmedabad coaching class dataset.

## Files
- `make_coaching_data.py`: generates 150 student records using NumPy seed 42.
- `coaching_marks.csv`: generated valid dataset.
- `wrong_file.csv`: five-row invalid test CSV containing only columns `a` and `b`.
- `coaching_explorer/app.py`: Streamlit CSV uploader, preview, validation, and filters.
- `requirements.txt`: required Python packages.

## Run locally

```bash
pip install -r requirements.txt
python make_coaching_data.py
streamlit run coaching_explorer/app.py
```

Upload `coaching_marks.csv` to test the working explorer. Upload `wrong_file.csv` to test the missing-column validation.

## GitHub

Create a **public** repository named `coaching_explorer`, then run these commands from this project folder:

```bash
git init
git add .
git commit -m "Add coaching CSV explorer"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/coaching_explorer.git
git push -u origin main
```

After running the app, capture the valid upload screen as `good_upload.png` and the invalid upload screen as `wrong_upload.png`, then add and push those screenshots.
