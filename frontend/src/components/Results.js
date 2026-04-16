import React from 'react';

function Results({ result, onNewAnalysis }) {
  if (!result) {
    return (
      <div className="results-container">
        <div className="results-card result-summary">
          <h2>Analysis Results</h2>
          <p className="no-visualization">No analysis to display yet.</p>
          <button className="btn-new-analysis" onClick={onNewAnalysis}>
            Analyze New Scan
          </button>
        </div>
      </div>
    );
  }

  const getRiskClass = (riskLevel) => {
    if (riskLevel === 'High') return 'high-risk';
    if (riskLevel === 'Medium') return 'medium-risk';
    return 'low-risk';
  };
  
  // Debug: Log the result to see what we're receiving
  console.log('Results data:', result);
  console.log('Visualizations:', result.visualizations);
  
  // Check if this is Parkinson's result (has pdProbability)
  const isParkinson = result.pdProbability !== undefined && result.pdProbability !== null;
  const diseaseDisplay = result.disease === 'Parkinsons' ? "Parkinson's Disease" : 
                        result.disease === 'Alzheimer' ? "Alzheimer's Disease" : 
                        result.disease === 'BrainTumor' ? "Brain Tumor" :
                        result.disease === 'NoDisease' ? "No Disease Detected" : result.disease;

  const normalizeImageList = (maybeList) => {
    if (!maybeList) return [];
    if (!Array.isArray(maybeList)) return [];
    return maybeList
      .map((item, idx) => {
        if (!item) return null;
        if (typeof item === 'string') return { slice_index: idx, url: item };
        if (typeof item === 'object' && item.url) return item;
        return null;
      })
      .filter(Boolean);
  };

  const visualizations = result.visualizations || {};
  const limeImages = normalizeImageList(visualizations.lime_images);
  const gradcamImages = normalizeImageList(visualizations.gradcam_images);
  const heatmapImages = normalizeImageList(visualizations.heatmap_images);

  // Backward compatibility (older single-image fields)
  if (gradcamImages.length === 0 && typeof visualizations.gradcam === 'string') {
    gradcamImages.push({ slice_index: 0, url: visualizations.gradcam });
  }
  if (heatmapImages.length === 0 && typeof visualizations.heatmap === 'string') {
    heatmapImages.push({ slice_index: 0, url: visualizations.heatmap });
  }

  const hasVisualizations = limeImages.length > 0 || gradcamImages.length > 0 || heatmapImages.length > 0;
  
  console.log('Has visualizations:', hasVisualizations);
  
  // Base URL for visualization images (Python AI service)
  const PYTHON_AI_URL = 'http://localhost:5001';

  return (
    <div className="results-container">
      {/* TOP: Classification Result (statement-only) */}
      <div className="results-card result-summary">
        <h2>Analysis Results - {diseaseDisplay}</h2>

        <div className="result-summary-content">
          <div className="result-item-inline">
            <span className="result-value">{result.statement || (isParkinson ? "Parkinson's disease result" : "Analysis result")}</span>
          </div>
        </div>

        <button className="btn-new-analysis" onClick={onNewAnalysis}>
          Analyze New Scan
        </button>
      </div>

      {/* Main Layout: LEFT (LIME) | RIGHT (Grad-CAM + Heatmap) */}
      {hasVisualizations && (
        <div className="visualizations-container">
          {/* LEFT SIDE: LIME Images */}
          <div className="lime-panel">
            <h3>LIME Visualization</h3>
            <div className="lime-images">
              {limeImages.length > 0 ? (
                limeImages.map((limeImg, idx) => (
                  <div key={idx} className="lime-image-wrapper">
                    <img
                      src={`${PYTHON_AI_URL}${limeImg.url}`}
                      alt={`LIME Slice ${typeof limeImg.slice_index === 'number' ? limeImg.slice_index : idx}`}
                    />
                  </div>
                ))
              ) : (
                <p className="no-visualization">LIME visualization not available</p>
              )}
            </div>
          </div>

          {/* RIGHT SIDE: Grad-CAM (top) + Heatmap (bottom) */}
          <div className="right-panel">
            {/* TOP RIGHT: Grad-CAM */}
            <div className="gradcam-panel">
              <h3>Grad-CAM Visualization</h3>
              {gradcamImages.length > 0 ? (
                <div className="vis-list">
                  {gradcamImages.map((img, idx) => (
                    <div key={idx} className="vis-item">
                      <img src={`${PYTHON_AI_URL}${img.url}`} alt="Grad-CAM" className="vis-image" />
                    </div>
                  ))}
                </div>
              ) : (
                <p className="no-visualization">Grad-CAM not available</p>
              )}
            </div>

            {/* BOTTOM RIGHT: Heatmap */}
            <div className="heatmap-panel">
              <h3>Heatmap Overlay</h3>
              {heatmapImages.length > 0 ? (
                <div className="vis-list">
                  {heatmapImages.map((img, idx) => (
                    <div key={idx} className="vis-item">
                      <img src={`${PYTHON_AI_URL}${img.url}`} alt="Heatmap" className="vis-image" />
                    </div>
                  ))}
                </div>
              ) : (
                <p className="no-visualization">Heatmap not available</p>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default Results;
