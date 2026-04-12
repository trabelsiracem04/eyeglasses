# Virtual Glasses Try-On Web Platform

A modern, minimalist web application for customers to try on different glasses styles using AI-powered facial landmark detection.

## Features

- ✨ Clean, modern UI with premium dark navy/charcoal/gold color scheme
- 📸 Drag & drop photo upload with full image preview
- 👓 11 different glasses styles to choose from
- 🎯 Real-time glasses try-on with AI
- 🖼️ Before/after slider to compare results
- ⬇️ Download result images
- 🚀 Fast, local processing (no cloud needed)

## 3-Page Application Flow

### **Page 1: Upload & Select**
- **Left Panel (50%):** Photo upload zone with drag & drop
- **Right Panel (50%):** Grid of 11 glasses styles to choose from
- Glasses grid appears only after photo is uploaded

### **Page 2: Glasses Details**
- Full-screen view of selected glasses
- Left panel: Large glasses image display
- Right panel: Glasses name, description, price, tags
- Previous/Next buttons to browse other styles
- "Try On" button to apply glasses to your photo

### **Page 3: Try-On Result**
- **Left Panel (60%):** Before/after slider to compare
- **Right Panel (40%):** Detection results, glasses name, download & navigation buttons
- Download button saves the result with glasses applied

## Technology Stack

- **Backend:** FastAPI (Python) on port 8000
- **Frontend:** React + Vite + Tailwind CSS on port 5173
- **Model:** ResNet18 with 3-point facial landmarks
- **State Management:** React Context API (SessionContext)

## Quick Start

### Prerequisites
- Python 3.8+
- Node.js 16+
- npm or yarn

### Installation & Running

#### 1. Backend Setup (Terminal 1)

```bash
cd web/backend
pip install -r requirements.txt
python app.py
```

Backend runs at `http://localhost:8000`  
API Docs: `http://localhost:8000/docs`

#### 2. Frontend Setup (Terminal 2)

```bash
cd web/frontend
npm install
npm run dev
```

Frontend runs at `http://localhost:5173`

#### 3. Access the Application

Open: **http://localhost:5173**

## Usage

1. **Upload Photo:** Drag or click to upload your photo
2. **Select Glasses:** Choose a style from the grid
3. **View Details:** Review glasses on the detail page
4. **Try On:** Click "Try On" to apply glasses to your photo
5. **Compare:** Drag the slider to see before/after
6. **Download:** Save your result or try other glasses

## API Endpoints

- `GET /api/glasses` - List all glasses with metadata
- `POST /api/tryon` - Apply glasses to photo (input: photo + glasses_id)
- `GET /health` - Health check

## Project Structure

```
web/
├── backend/
│   ├── app.py              # FastAPI main app with CORS enabled
│   ├── requirements.txt    # Python dependencies
│   └── routes/
│       ├── glasses.py      # Glasses metadata endpoints
│       └── tryon.py        # Try-on processing endpoint
│
└── frontend/
    ├── src/
    │   ├── pages/
    │   │   ├── UploadPage.jsx
    │   │   ├── GlassesDetailPage.jsx
    │   │   └── TryOnResultPage.jsx
    │   ├── components/
    │   │   ├── Header.jsx
    │   │   ├── PhotoUploader.jsx
    │   │   ├── BeforeAfterSlider.jsx
    │   │   └── LoadingSpinner.jsx
    │   ├── contexts/
    │   │   └── SessionContext.jsx    # Global state management
    │   ├── App.jsx
    │   ├── main.jsx
    │   └── index.css
    ├── package.json
    ├── vite.config.js
    └── tailwind.config.js
```

## Recent Updates (Current Build)

### UI/UX Improvements
- ✅ Base font-size: 16px on html/body for consistency
- ✅ Section titles: 18px font-weight 500
- ✅ Glasses cards: 140px height, 1.5px borders, 100×50px images
- ✅ Upload zone: Full-screen dashed border with 48px icon, 18px text

### Layout Fixes
- ✅ Fixed image cropping issue: Changed `object-fit: cover` → `object-fit: contain`
- ✅ Fixed display layout: Removed hardcoded `calc(100vh - 52px)` math
- ✅ Implemented dynamic flex-based sizing for all pages
- ✅ Removed `aspect-[3/4]` constraint on before/after slider
- ✅ Both panels now fill 100% available height without clipping

### Technical Improvements
- ✅ Global state management with SessionContext (uploadPhoto, selectGlasses, goToPage)
- ✅ Header with breadcrumb navigation showing progress
- ✅ Proper EXIF rotation support for uploaded photos
- ✅ Loading spinner during try-on processing
- ✅ Error handling with user-friendly messages
- ✅ Build verified with no errors

## Troubleshooting

### Backend won't start
- Check if port 8000 is available
- Verify Python 3.8+: `python --version`
- Install dependencies: `pip install -r requirements.txt`

### Frontend won't start
- Check if port 5173 is available
- Clear npm cache: `npm cache clean --force`
- Reinstall: `rm -rf node_modules && npm install`

### "No face detected" error
- Ensure face is clearly visible and frontal
- Try better lighting or a different photo
- Face must be at least 80×80 pixels

### API connection error
- Verify backend running at `http://localhost:8000`
- Check CORS settings in `backend/app.py`

## Performance

- Typical processing time: 2-5 seconds per photo
- Depends on photo resolution and system specs
- GPU acceleration supported (auto-detected)

## License

Proprietary - Virtual Glasses Try-On Platform
