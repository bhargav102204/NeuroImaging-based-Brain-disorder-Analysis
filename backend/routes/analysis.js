const express = require('express');
const router = express.Router();
const multer = require('multer');
const axios = require('axios');
const fs = require('fs');
const path = require('path');
const authMiddleware = require('../middleware/auth');
const Analysis = require('../models/Analysis');

// Configure multer for file upload
const storage = multer.diskStorage({
  destination: function (req, file, cb) {
    const uploadDir = path.join(__dirname, '../uploads');
    if (!fs.existsSync(uploadDir)) {
      fs.mkdirSync(uploadDir, { recursive: true });
    }
    cb(null, uploadDir);
  },
  filename: function (req, file, cb) {
    const uniqueSuffix = Date.now() + '-' + Math.round(Math.random() * 1E9);
    cb(null, file.fieldname + '-' + uniqueSuffix + path.extname(file.originalname));
  }
});

const upload = multer({ 
  storage: storage,
  limits: { fileSize: 500 * 1024 * 1024 } // 500MB limit
});

// Python AI service URL
const AI_SERVICE_URL = process.env.AI_SERVICE_URL || 'http://localhost:5001';
// Axios timeout: 0 means "no timeout" (wait indefinitely)
const AI_REQUEST_TIMEOUT_MS = Number(process.env.AI_REQUEST_TIMEOUT_MS || 0);
const AI_REQUEST_MAX_RETRIES = Number(process.env.AI_REQUEST_MAX_RETRIES || 3);
const AI_REQUEST_RETRY_DELAY_MS = Number(process.env.AI_REQUEST_RETRY_DELAY_MS || 1000);

function sleep(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

async function postToAiWithRetry(url, payload, axiosOptions) {
  let lastError = null;

  for (let attempt = 1; attempt <= AI_REQUEST_MAX_RETRIES; attempt++) {
    try {
      return await axios.post(url, payload, axiosOptions);
    } catch (error) {
      lastError = error;
      const isTransientConnectionError = ['ECONNREFUSED', 'ECONNRESET', 'ETIMEDOUT', 'EHOSTUNREACH'].includes(error.code);

      if (!isTransientConnectionError || attempt === AI_REQUEST_MAX_RETRIES) {
        throw error;
      }

      console.warn(`AI request attempt ${attempt} failed (${error.code}). Retrying in ${AI_REQUEST_RETRY_DELAY_MS}ms...`);
      await sleep(AI_REQUEST_RETRY_DELAY_MS);
    }
  }

  throw lastError;
}

// Upload and analyze
router.post('/upload', authMiddleware, upload.single('file'), async (req, res) => {
  let uploadedFilePath = null;
  let extractedDir = null;
  
  try {
    if (!req.file) {
      return res.status(400).json({ error: 'No file uploaded' });
    }
    
    const requestedDiseaseType = String(req.body.diseaseType || 'all').toLowerCase();
    const diseaseType = ['all', 'parkinson', 'alzheimer', 'braintumor'].includes(requestedDiseaseType)
      ? requestedDiseaseType
      : 'all';
    uploadedFilePath = req.file.path;
    const fileExtension = path.extname(req.file.originalname).toLowerCase();
    
    console.log(`Processing ${diseaseType} analysis with file: ${req.file.originalname}`);
    
    if (![ '.jpg', '.jpeg', '.png'].includes(fileExtension)) {
      fs.unlinkSync(uploadedFilePath);
      return res.status(400).json({ 
        error: 'Please upload an image file (JPG, JPEG, or PNG).'
      });
    }

    const aiServicePayload = {
      diseaseType,
      image_path: uploadedFilePath,
      original_file_name: req.file.originalname
    };
    
    // Send to Python AI service
    console.log(`Sending to AI service for ${diseaseType} analysis...`);

    const aiStart = Date.now();
    const aiResponse = await postToAiWithRetry(`${AI_SERVICE_URL}/api/predict`, aiServicePayload, {
      timeout: AI_REQUEST_TIMEOUT_MS
    });
    console.log(`AI service responded in ${((Date.now() - aiStart) / 1000).toFixed(2)}s`);
    
    const result = aiResponse.data;
    
    // Normalize mixed response formats (Parkinson vs Alzheimer/BrainTumor)
    const numericConfidence = toNumberOrNull(result.confidence);
    const pdProbability = toNumberOrNull(result.pd_probability) ?? numericConfidence ?? 0;
    const controlProbability = toNumberOrNull(result.control_probability) ??
      (numericConfidence !== null ? clampProbability(1 - numericConfidence) : clampProbability(1 - pdProbability));
    const riskLevel = normalizeLevel(result.risk_level) ||
      (numericConfidence !== null ? getRiskLevel(numericConfidence) : 'Low');
    const confidenceLevel = normalizeLevel(result.confidence_level) ||
      normalizeLevel(result.confidence) ||
      (numericConfidence !== null ? getConfidenceLevel(numericConfidence) : 'Low');

    // Save analysis to database
    const analysis = new Analysis({
      userId: req.userId,
      fileName: req.file.originalname,
      disease: result.disease || diseaseType,
      pdProbability: clampProbability(pdProbability),
      controlProbability: clampProbability(controlProbability),
      riskLevel,
      confidence: confidenceLevel,
      slicesUsed: result.slices_used || 1
    });
    
    await analysis.save();
    
    // Cleanup
    cleanupFiles(uploadedFilePath, extractedDir);
    
    res.json({
      message: 'Analysis completed successfully',
      result: {
        disease: result.disease,
        statement: result.statement,
        prediction: result.prediction,
        confidence: result.confidence,
        pdProbability: result.pd_probability,
        controlProbability: result.control_probability,
        riskLevel: result.risk_level,
        confidenceLevel: result.confidence_level,
        slicesUsed: result.slices_used,
        // Pass explainability outputs through to the frontend
        visualizations: result.visualizations || null
      }
    });
    
  } catch (error) {
    console.error('Analysis error:', error);
    
    // Cleanup on error
    if (uploadedFilePath && fs.existsSync(uploadedFilePath)) {
      fs.unlinkSync(uploadedFilePath);
    }
    if (extractedDir && fs.existsSync(extractedDir)) {
      fs.rmSync(extractedDir, { recursive: true, force: true });
    }
    
    if (error.response) {
      res.status(error.response.status || 500).json({ 
        error: 'AI service error', 
        message: error.response.data?.error || 'Unknown error from AI service' 
      });
    } else if (error.code === 'ECONNREFUSED') {
      res.status(503).json({ 
        error: 'AI service unavailable', 
        message: 'Cannot connect to AI service. Please ensure Python service is running.' 
      });
    } else {
      res.status(500).json({ 
        error: 'Analysis failed', 
        message: error.message 
      });
    }
  }
});

// Get user's analysis history
router.get('/history', authMiddleware, async (req, res) => {
  try {
    const analyses = await Analysis.find({ userId: req.userId })
      .sort({ createdAt: -1 })
      .limit(20);
    
    res.json({ analyses });
  } catch (error) {
    console.error('Get history error:', error);
    res.status(500).json({ error: 'Failed to retrieve analysis history' });
  }
});

// Helper function to cleanup files
function cleanupFiles(filePath, dirPath) {
  try {
    if (filePath && fs.existsSync(filePath)) {
      fs.unlinkSync(filePath);
    }
    if (dirPath && fs.existsSync(dirPath)) {
      fs.rmSync(dirPath, { recursive: true, force: true });
    }
  } catch (error) {
    console.error('Cleanup error:', error);
  }
}

// Helper function to determine risk level from confidence
function getRiskLevel(confidence) {
  if (confidence >= 0.7) return 'High';
  if (confidence >= 0.4) return 'Medium';
  return 'Low';
}

function toNumberOrNull(value) {
  if (typeof value === 'number' && Number.isFinite(value)) return value;
  if (typeof value === 'string' && value.trim() !== '') {
    const parsed = Number(value);
    if (Number.isFinite(parsed)) return parsed;
  }
  return null;
}

function clampProbability(value) {
  const numeric = toNumberOrNull(value);
  if (numeric === null) return 0;
  if (numeric < 0) return 0;
  if (numeric > 1) return 1;
  return numeric;
}

function normalizeLevel(value) {
  if (typeof value !== 'string') return null;
  const normalized = value.trim().toLowerCase();
  if (normalized === 'high') return 'High';
  if (normalized === 'medium') return 'Medium';
  if (normalized === 'low') return 'Low';
  return null;
}

// Helper function to determine confidence level
function getConfidenceLevel(confidence) {
  const diff = Math.abs(confidence - 0.5);
  if (diff >= 0.3) return 'High';
  if (diff >= 0.15) return 'Medium';
  return 'Low';
}

module.exports = router;
