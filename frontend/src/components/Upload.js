import React, { useState } from 'react';
import axios from 'axios';

const API_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000/api';

function Upload({ onAnalysisComplete, loading, setLoading }) {
  const [selectedFile, setSelectedFile] = useState(null);
  const [selectedDisease, setSelectedDisease] = useState('');
  const [error, setError] = useState('');
  const [dragOver, setDragOver] = useState(false);

  const handleFileSelect = (e) => {
    const file = e.target.files[0];
    if (file) {
      validateAndSetFile(file);
    }
  };

  const validateAndSetFile = (file) => {
    setError('');
    
    const fileName = file.name.toLowerCase();
    
    if (!fileName.match(/\.(jpg|jpeg|png)$/)) {
      setError('Please upload an image file (JPG, JPEG, or PNG).');
      return;
    }
    
    if (fileName.endsWith('.zip')) {
      setError('Please upload a single image file, not a ZIP archive.');
      return;
    }
    
    setSelectedFile(file);
  };

  const handleDragOver = (e) => {
    e.preventDefault();
    setDragOver(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setDragOver(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) {
      validateAndSetFile(file);
    }
  };

  const handleUpload = async () => {
    if (!selectedDisease) {
      setError('Please select a disease type first.');
      return;
    }
    if (!selectedFile) {
      setError('Please select a file first');
      return;
    }

    setLoading(true);
    setError('');

    const formData = new FormData();
    formData.append('file', selectedFile);
    formData.append('diseaseType', selectedDisease);

    try {
      const token = localStorage.getItem('token');
      const response = await axios.post(`${API_URL}/analysis/upload`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
          'Authorization': `Bearer ${token}`
        },
        // Infinite timeout so long-running DICOM + explainability doesn't fail on the client
        timeout: 0
      });

      onAnalysisComplete(response.data.result);
    } catch (err) {
      const message = err.code === 'ECONNABORTED' || (typeof err.message === 'string' && err.message.toLowerCase().includes('timeout'))
        ? 'Upload timed out. The analysis is taking longer than expected. Please try again or keep the AI service running.'
        : err.response?.data?.message || err.response?.data?.error || 'Upload failed. Please try again.';

      if (err.code === 'ECONNABORTED' || (typeof err.message === 'string' && err.message.toLowerCase().includes('timeout'))) {
        setError(message);
      } else {
        setError(message);
      }
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="upload-container">
        <div className="processing">
          <div className="spinner"></div>
          <h3>Processing Scan...</h3>
          <p>This may take a few minutes. Please wait.</p>
          <p style={{ marginTop: '10px', fontSize: '12px', color: '#999' }}>
            Preprocessing → Running AI Model → Generating Explainability Visualizations
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="upload-container">
      <h2>Upload Medical Scan</h2>

      <div className="disease-selector">
        <p><strong>Select Disease Type:</strong></p>
        <div className="disease-buttons">
          <button
            type="button"
            className={`btn-disease ${selectedDisease === 'parkinson' ? 'active' : ''}`}
            onClick={() => setSelectedDisease('parkinson')}
          >
            Parkinson's
          </button>
          <button
            type="button"
            className={`btn-disease ${selectedDisease === 'alzheimer' ? 'active' : ''}`}
            onClick={() => setSelectedDisease('alzheimer')}
          >
            Alzheimer's
          </button>
          <button
            type="button"
            className={`btn-disease ${selectedDisease === 'braintumor' ? 'active' : ''}`}
            onClick={() => setSelectedDisease('braintumor')}
          >
            Brain Tumor
          </button>
        </div>
      </div>

      <div className="upload-info">
        <p><strong>Upload Requirements:</strong></p>
        <>
          <p>• Upload a single brain MRI scan image</p>
          <p>• Supported formats: JPG, JPEG, PNG</p>
          <p>• Image should be clear and properly aligned</p>
        </>
      </div>

      {error && <div className="error-message">{error}</div>}

      <div
        className={`upload-area ${dragOver ? 'drag-over' : ''}`}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        onClick={() => document.getElementById('fileInput').click()}
      >
        <div className="upload-icon">🖼️</div>
        <h3>Drag and Drop Image File Here</h3>
        <p>or</p>
        <button type="button" className="btn-select">
          Select Image File
        </button>
        <input
          type="file"
          id="fileInput"
          className="file-input"
          accept=".jpg,.jpeg,.png"
          onChange={handleFileSelect}
        />
      </div>

      {selectedFile && (
        <div className="selected-file">
          <p><strong>Selected File:</strong> {selectedFile.name}</p>
          <p><strong>Size:</strong> {(selectedFile.size / (1024 * 1024)).toFixed(2)} MB</p>
        </div>
      )}

      <button
        className="btn-upload"
        onClick={handleUpload}
        disabled={!selectedFile || !selectedDisease || loading}
      >
        {loading ? 'Analyzing...' : 'Upload and Analyze'}
      </button>
    </div>
  );
}

export default Upload;
