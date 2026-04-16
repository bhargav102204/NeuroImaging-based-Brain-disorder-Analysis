# Neuroimaging - Parkinson's Disease MRI Screening App

A full-stack web application that performs Parkinson's disease screening from MRI DICOM series using deep learning.

## ⚠️ Medical Disclaimer

**This system provides AI-based screening support only and does not replace professional medical diagnosis.**

This application is intended for research and screening support purposes. Always consult with qualified healthcare professionals for proper diagnosis and treatment.

## 🏗️ Tech Stack

### Frontend
- React (JavaScript)
- CSS (custom styling)
- Axios for API calls

### Backend
- Node.js
- Express.js
- MongoDB (with Mongoose)
- JWT Authentication
- Multer (file uploads)

### AI Service
- Python 3.8+
- Flask
- PyTorch
- Libraries: pydicom, nibabel, numpy, scipy

## 📁 Project Structure

```
D:\Neuroimaging\
├── backend/                 # Node.js/Express backend
│   ├── models/             # Mongoose models
│   ├── routes/             # API routes
│   ├── middleware/         # Authentication middleware
│   ├── uploads/            # Temporary upload folder
│   ├── server.js           # Main server file
│   ├── package.json
│   └── .env.example
│
├── python-ai/              # Python AI service
│   ├── app.py             # Flask application
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/               # React frontend
│   ├── public/
│   ├── src/
│   │   ├── components/    # React components
│   │   ├── App.js
│   │   ├── App.css
│   │   └── index.js
│   ├── package.json
│   └── .env.example
│
└── PPMI Model Path/
    └── best_model.pth     # PyTorch model file
```

## 🚀 Setup Instructions

### Prerequisites

1. **Node.js** (v16 or higher) - [Download](https://nodejs.org/)
2. **Python** (3.8 or higher) - [Download](https://www.python.org/)
3. **MongoDB** - [Download](https://www.mongodb.com/try/download/community) or use MongoDB Atlas
4. **Git** (optional)

### Step 1: Setup Backend

```cmd
cd backend
npm install
```

Create a `.env` file in the `backend` folder:
```
PORT=5000
MONGODB_URI=mongodb://localhost:27017/neuroimaging
JWT_SECRET=your-secret-key-change-this-in-production
AI_SERVICE_URL=http://localhost:5001
```

**Start MongoDB** (if using local installation):
```cmd
mongod
```

**Run the backend**:
```cmd
node server.js
```

Backend will run on `http://localhost:5000`

### Step 2: Setup Python AI Service

```cmd
cd python-ai
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Create a `.env` file in the `python-ai` folder:
```
PORT=5001
MODEL_PATH=D:\Neuroimaging\PPMI Model Path\best_model.pth
```

**Run the AI service**:
```cmd
python app.py
```

AI service will run on `http://localhost:5001`

### Step 3: Setup Frontend

```cmd
cd frontend
npm install
```

Create a `.env` file in the `frontend` folder:
```
REACT_APP_API_URL=http://localhost:5000/api
```

**Run the frontend**:
```cmd
npm start
```

Frontend will open automatically at `http://localhost:3000`

## 📝 Usage Guide

### 1. User Registration
- Open the application in your browser
- Click "Register here" 
- Fill in your name, email, and password
- Click "Register"

### 2. User Login
- Enter your email and password
- Click "Login"

### 3. Upload MRI Scan
- Prepare a ZIP file containing DICOM files (minimum 50 slices)
- Drag and drop the ZIP file or click "Select ZIP File"
- Click "Upload and Analyze"
- Wait for processing (may take 2-5 minutes)

### 4. View Results
The system will display:
- Disease: Parkinsons
- Parkinson's Probability
- Control Probability  
- Risk Level (Low/Medium/High)
- Confidence Level
- Number of DICOM slices processed

### 5. New Analysis
- Click "Analyze New Scan" to upload another MRI scan

## 🔧 API Endpoints

### Authentication
- `POST /api/auth/register` - Register new user
- `POST /api/auth/login` - User login
- `GET /api/auth/me` - Get current user (protected)

### Analysis
- `POST /api/analysis/upload` - Upload and analyze DICOM (protected)
- `GET /api/analysis/history` - Get analysis history (protected)

### AI Service
- `GET /api/health` - Health check
- `POST /api/predict` - Run prediction on DICOM folder

## 📋 Upload Requirements

### ✅ Accepted
- ZIP file containing multiple DICOM (.dcm) files
- Minimum 50 DICOM slices required

### ❌ Rejected
- Single .dcm file → Error: "Please upload the full DICOM folder or ZIP."
- Image files (.jpg, .png) → Message: "Photo-based analysis not supported yet."
- Non-ZIP archives

## 🧠 Medical Imaging Pipeline

The application processes MRI scans through the following pipeline:

1. **DICOM Loading**
   - Loads all .dcm files from uploaded ZIP
   - Validates minimum slice count (≥ 50)
   - Sorts slices by InstanceNumber or ImagePositionPatient

2. **DICOM → NIfTI Conversion**
   - Stacks 2D DICOM slices into 3D volume
   - Preserves spatial information (pixel spacing, slice thickness)
   - Creates NIfTI format image

3. **Preprocessing**
   - Normalizes intensity values (0-1 range)
   - Resamples to standard size: 128 × 128 × 128
   - Applies interpolation for smooth resampling

4. **Model Inference**
   - Loads PyTorch model from `best_model.pth`
   - Runs 3D CNN inference
   - Generates probability scores
   - Calculates risk level and confidence

## 🔐 Security Features

- Password hashing using bcrypt
- JWT-based authentication
- Protected API routes
- Token expiration (7 days)
- Input validation
- File type validation

## ⚙️ Configuration

### Backend Configuration (.env)
- `PORT` - Backend server port (default: 5000)
- `MONGODB_URI` - MongoDB connection string
- `JWT_SECRET` - Secret key for JWT tokens
- `AI_SERVICE_URL` - Python AI service URL

### Python AI Configuration (.env)
- `PORT` - AI service port (default: 5001)
- `MODEL_PATH` - Path to PyTorch model file

### Frontend Configuration (.env)
- `REACT_APP_API_URL` - Backend API URL

## 🐛 Troubleshooting

### Backend Issues
- **MongoDB connection error**: Ensure MongoDB is running
- **Port already in use**: Change PORT in .env file
- **JWT errors**: Check JWT_SECRET is set properly

### Python AI Issues
- **Model not loading**: Verify MODEL_PATH is correct
- **Import errors**: Reinstall requirements: `pip install -r requirements.txt`
- **Memory errors**: Reduce batch size or use smaller input volumes

### Frontend Issues
- **Cannot connect to backend**: Verify backend is running and REACT_APP_API_URL is correct
- **Upload fails**: Check file format (must be .zip)
- **Build errors**: Delete node_modules and run `npm install` again

### DICOM Processing Issues
- **"Insufficient DICOM slices"**: Upload must contain at least 50 .dcm files
- **"No DICOM files found"**: Ensure ZIP contains actual .dcm files
- **Processing timeout**: Large files may take 5+ minutes

## 🔄 Development Workflow

### Starting the Application

**Terminal 1 - MongoDB** (if local):
```cmd
mongod
```

**Terminal 2 - Backend**:
```cmd
cd backend
node server.js
```

**Terminal 3 - Python AI**:
```cmd
cd python-ai
venv\Scripts\activate
python app.py
```

**Terminal 4 - Frontend**:
```cmd
cd frontend
npm start
```

## 📊 Model Information

- **Dataset**: PPMI (Parkinson's Progression Markers Initiative)
- **Architecture**: 3D CNN
- **Input Shape**: 128 × 128 × 128 (3D volume)
- **Output**: Binary classification (Control vs Parkinson's)
- **Framework**: PyTorch

## 🌟 Features

✅ User authentication (register/login)  
✅ JWT-based session management  
✅ DICOM ZIP upload with validation  
✅ Automatic DICOM → NIfTI conversion  
✅ Preprocessing and normalization  
✅ 3D CNN model inference  
✅ Real-time processing status  
✅ Detailed results visualization  
✅ Analysis history tracking  
✅ Responsive medical UI  
✅ Error handling and validation  
✅ Medical disclaimer compliance  

## 📄 License

This project is for educational and research purposes only.

## 🤝 Support

For issues or questions:
1. Check the Troubleshooting section
2. Verify all services are running
3. Check console logs for error messages
4. Ensure all dependencies are installed correctly

---

**Remember**: This is a screening support tool. Always consult healthcare professionals for medical decisions.
