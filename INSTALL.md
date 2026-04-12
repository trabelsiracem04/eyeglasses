# Installation Guide

This project requires both Python (backend) and Node.js (frontend).

## Prerequisites

- **Python 3.9+** (with .venv314 environment already set up)
- **Node.js 18+** (LTS recommended)
- **npm 9+** (comes with Node.js)

## Installation Steps

### 1. Install Node.js & npm

Download and install from https://nodejs.org/ (LTS version recommended)

Verify installation:
```bash
node --version
npm --version
```

### 2. Python Backend Dependencies

Already installed in `.venv314` environment:
```
fastapi==0.104.1
uvicorn[standard]==0.24.0
python-multipart==0.0.6
python-dotenv==1.0.0
```

If you need to reinstall, activate `.venv314` and run:
```bash
cd web/backend
pip install -r requirements.txt
```

### 3. Frontend Dependencies (Node.js)

Install all frontend dependencies:
```bash
cd web/frontend
npm install
```

This will install:
- **react** ^18.2.0 - React library
- **react-dom** ^18.2.0 - React DOM renderer
- **vite** ^5.0.8 - Build tool and dev server
- **tailwindcss** ^3.3.6 - CSS framework
- **postcss** ^8.4.32 - CSS processor
- **autoprefixer** ^10.4.16 - CSS vendor prefixer
- **@vitejs/plugin-react** ^4.2.1 - Vite React plugin
- **@types/react** ^18.2.43 - React TypeScript types
- **@types/react-dom** ^18.2.17 - React DOM TypeScript types

## Running the Application

### Start Backend
```bash
.\start_backend.bat
```
Backend will run at: http://localhost:8000

### Start Frontend
```bash
cd web/frontend
npm run dev
```
Frontend will run at: http://localhost:5173

### API Documentation
Once backend is running, visit: http://localhost:8000/docs

## File Structure

```
web/
├── backend/
│   ├── app.py
│   ├── requirements.txt           (Python dependencies)
│   └── routes/
├── frontend/
│   ├── package.json               (Node.js dependencies)
│   ├── package-lock.json          (Generated after npm install)
│   └── src/
└── README.md
```
