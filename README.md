# 🔐 eKYC Face Verification & Forgery Detection

This project is a full-stack AI-powered identity verification system. It uses deep learning to compare two facial images and determine if they belong to the same person — and whether the faces are real or spoofed (e.g., deepfakes, masks, photos).

## 📦 Features

- Siamese model for face matching (match score)
- Forgery classifier for liveness detection (liveness score)
- FastAPI backend for inference
- Streamlit frontend for uploading and visualizing results
- Face detection and alignment using MTCNN

---

## 🚀 How to Run This Project

### 1. Clone the Repository

git clone https://github.com/your-username/ekyc-verifier.git
cd ekyc-verifier

2. Create and Activate a Virtual Environment
   python -m venv venv

# On Windows:

venv\Scripts\activate

# On macOS/Linux:

source venv/bin/activate

3. Install Dependencies
   pip install -r requirements.txt

4. Start the FastAPI Backend
   uvicorn deployment.api:app --reload

#if does not work
cd deployment
uvicorn api:app --reload

This will start the backend at:
http://127.0.0.1:8000

5. Start the Streamlit Frontend
   Open a new terminal (with the same virtual environment activated):

terminal :
streamlit run app.py # if not working go to ui directory first

This will launch the UI at:
http://localhost:8501

🧠 How It Works

- Match Score: Measures how similar two faces are (0–1). Higher = more likely same person.
- Liveness Score: Detects if the face is real or spoofed. Higher = more likely real.
- Authenticity: Final verdict based on liveness threshold.

NOTE :: Extract the given Dataset in the data folder :
"https://drive.google.com/drive/folders/1jANfsUs9zoJpYBvd4EZ-L7OOotryzEBp?usp=sharing"

NOTE :: Train model siamese and forgery before running , and also increase or decrease there epochs and datasetsize
