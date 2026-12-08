# AutoDS Studio — Local AI Data Scientist

Full-stack autonomous data science application built with **FastAPI + Scikit-learn + PyTorch** (backend) and **React + Vite + Tailwind CSS v4 + Recharts** (frontend).

## Quick Start

### 1. Start the Python FastAPI Backend
```bash
cd backend
python3 -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

### 2. Start the React + Vite Frontend
Open a second terminal tab:
```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:5173` in your browser.
