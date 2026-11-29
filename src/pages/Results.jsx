import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import {
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  MapPin,
  AlertCircle,
  CheckCircle,
  Info,
  Layers,
  Eye,
  Activity,
  Grid,
  ShieldAlert,
  Clock,
  Check,
  X,
  Image as ImageIcon,
} from 'lucide-react';
import './Results.css';

const CLASS_DISPLAY = {
  atopic_dermatitis: 'Atopic Dermatitis',
  basal_cell_carcinoma: 'Basal Cell Carcinoma',
  benign_keratosis: 'Benign Keratosis',
  eczema: 'Eczema',
  melanocytic_nevus: 'Melanocytic Nevus',
  melanoma: 'Melanoma',
  psoriasis: 'Psoriasis',
  seborrheic_keratosis: 'Seborrheic Keratosis',
  tinea: 'Tinea (Fungal)',
  warts: 'Warts',
  nevus: 'Melanocytic Nevus',
};

const formatClassName = (id) =>
  CLASS_DISPLAY[id] || id.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());

const Results = () => {
  const navigate = useNavigate();
  const rawResults = sessionStorage.getItem('scan_results');
  const localPreview = sessionStorage.getItem('scan_imagePreview') || '';

  let resultsData = null;
  try {
    if (rawResults) resultsData = JSON.parse(rawResults);
  } catch (e) {
    console.error('Failed to parse scan_results:', e);
  }

  const conditions = (resultsData?.conditions || []).map((c, index) => ({
    id: index + 1,
    name: c.name,
    confidence: c.confidence,
    posteriorPct: c.posteriorPct,
    severity: c.severity,
    explanation: c.explanation,
    precautions: c.precautions || [],
    homecare: c.homeCare || [],
    medication: c.otcMedications || [],
  }));

  const [expandedId, setExpandedId] = useState(conditions[0]?.id || 1);
  const [consultExpanded, setConsultExpanded] = useState(true);
  const [camTab, setCamTab] = useState('overlay');

  useEffect(() => {
    if (!resultsData || conditions.length === 0) return;
    try {
      const existing = JSON.parse(localStorage.getItem('skincare_recent_scans') || '[]');
      const id = resultsData.diagnosisId || `scan_${resultsData.createdAt || Date.now()}`;
      if (!existing.some((item) => item.id === id)) {
        const now = new Date(resultsData.createdAt || Date.now());
        const entry = {
          id,
          date: now.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' }),
          time: now.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit' }),
          condition: conditions[0].name,
          severity: conditions[0].severity,
          confidence: conditions[0].confidence,
          thumbnail: localPreview || resultsData.uploadedImageUrl || null,
          fullResults: resultsData,
        };
        const updated = [entry, ...existing].slice(0, 10);
        localStorage.setItem('skincare_recent_scans', JSON.stringify(updated));
      }
    } catch {
      // Ignore storage errors
    }
  }, [resultsData, conditions, localPreview]);

  if (!resultsData || conditions.length === 0) {
    return (
      <div className="results-page fade-in container" style={{ textAlign: 'center', padding: '4rem 1rem' }}>
        <AlertCircle size={48} color="var(--primary)" style={{ margin: '0 auto 1rem' }} />
        <h2>No Analysis Results Found</h2>
        <p className="text-muted" style={{ marginBottom: '1.5rem' }}>
          Please upload a skin photo to run the local ML assessment and adaptive symptom questionnaire.
        </p>
        <button className="btn btn-primary" onClick={() => navigate('/upload')}>
          Start New Scan
        </button>
      </div>
    );
  }

  const toggleExpand = (id) => setExpandedId(expandedId === id ? null : id);

  const getSeverityClass = (severity) => {
    switch (severity) {
      case 'Mild': return 'severity-low';
      case 'Moderate': return 'severity-medium';
      case 'Serious': return 'severity-high';
      default: return '';
    }
  };

  const uploadedImg = localPreview || resultsData.uploadedImageUrl;
  const preliminaryPredictions = resultsData.preliminaryPredictions || [];
  const consultationSummary = resultsData.consultationSummary || [];
  const finalReasoning = resultsData.finalReasoning || null;
  const hasConsultation = consultationSummary.length > 0;
  const gradcamData = resultsData.gradcam || null;
  const visualFeatures = resultsData.visualFeatures || null;
  const similarCases = resultsData.similarCases || [];
  const openSet = resultsData.openSet || null;
  const uncertainty = resultsData.multiTierUncertainty || null;
  const predictionExplanation = resultsData.predictionExplanation || null;
  const performanceMs = resultsData.performanceMs || null;
  const hasSeriousCondition = resultsData.consultDoctorFlag || conditions.some((r) => r.severity === 'Serious');
  const containsSeriousCondition = conditions.some((r) => r.severity === 'Serious');

  return (
    <div className="results-page fade-in container">
      {openSet?.isUnknown && (
        <div className="open-set-banner slide-up">
          <ShieldAlert size={28} className="open-set-icon" />
          <div className="open-set-content">
            <h4>UNRECOGNIZED OR LOW-CERTAINTY CONDITION</h4>
            <p>{openSet.message}</p>
            <span className="open-set-subtext">
              The classifier withheld high-confidence categorization; please seek an in-person clinical evaluation.
            </span>
          </div>
        </div>
      )}

      {(containsSeriousCondition || resultsData.safetyAlert) && (
        <div className="critical-warning-banner slide-up">
          <div className="critical-warning-content">
            <div className="critical-warning-header">
              <AlertTriangle size={32} className="critical-warning-icon" />
              <h3>DERMATOLOGIST EVALUATION RECOMMENDED</h3>
            </div>
            <p>
              {resultsData.safetyMessage ||
                'Our assessment flagged potential serious conditions or warning symptoms. Please schedule a prompt in-person evaluation with a board-certified dermatologist.'}
            </p>
            <button className="btn-danger-alert" onClick={() => navigate('/doctor')}>
              <MapPin size={18} /> Find a Dermatologist Nearby
            </button>
          </div>
        </div>
      )}

      <div className="medical-disclaimer slide-up">
        <AlertTriangle size={24} className="disclaimer-icon" />
        <div>
          <h4>Educational Screening Summary (Not a Medical Diagnosis)</h4>
          <p>{resultsData.disclaimer}</p>
        </div>
      </div>

      {uncertainty && (
        <div className="uncertainty-card slide-up">
          <div className="uncertainty-header">
            <div className="uncertainty-badge-group">
              <span className="uncertainty-label">Assessment Certainty:</span>
              <span className={`uncertainty-tier-badge tier-${uncertainty.tier?.toLowerCase().replace(/\s+/g, '-')}`}>
                {uncertainty.tier} ({uncertainty.scorePct}%)
              </span>
              {resultsData.riskScore && (
                <span className="uncertainty-label" style={{ marginLeft: '0.75rem' }}>
                  Risk: <strong>{resultsData.riskScore}</strong>
                </span>
              )}
            </div>
            {performanceMs?.inference != null && (
              <div className="telemetry-chip">
                <Clock size={12} />
                <span>ML: {performanceMs.inference}ms | Total: {performanceMs.total_pipeline}ms</span>
              </div>
            )}
          </div>
          <p className="uncertainty-rationale">{uncertainty.rationale}</p>
        </div>
      )}

      {/* Uploaded Image + Preliminary Visual Predictions */}
      {(uploadedImg || preliminaryPredictions.length > 0) && (
        <div className="xcdss-grid slide-up" style={{ marginBottom: '1.5rem' }}>
          {uploadedImg && (
            <div className="gradcam-card">
              <div className="gradcam-header">
                <h4><ImageIcon size={18} /> Uploaded Image</h4>
              </div>
              <div className="gradcam-image-container">
                <img src={uploadedImg} alt="Uploaded skin concern" className="cam-img" />
              </div>
              {resultsData.imageQuality?.warnings?.length > 0 && (
                <p className="cam-disclaimer">{resultsData.imageQuality.warnings[0]}</p>
              )}
            </div>
          )}

          {preliminaryPredictions.length > 0 && (
            <div className="visual-features-card">
              <h4><Activity size={18} /> Preliminary Image Classifier Output</h4>
              <div className="feature-bars-list">
                {preliminaryPredictions.slice(0, 5).map((p) => (
                  <div className="f-bar-row" key={p.class}>
                    <span>{p.disease}</span>
                    <div className="f-track">
                      <div className="f-fill" style={{ width: `${p.confidence}%` }} />
                    </div>
                    <span>{p.confidence}%</span>
                  </div>
                ))}
              </div>
              <p className="text-xs text-muted" style={{ marginTop: '0.75rem' }}>
                Model: {resultsData.modelVersion || resultsData.backbone || 'EfficientNet-B3'}
              </p>
            </div>
          )}
        </div>
      )}

      {/* Grad-CAM++ + Real Extracted Visual Features */}
      {(gradcamData?.available || visualFeatures?.available) && (
        <div className="xcdss-grid slide-up delay-1">
          {gradcamData?.available && (
            <div className="gradcam-card">
              <div className="gradcam-header">
                <h4><Layers size={18} /> Grad-CAM++ Visual Attention</h4>
                <div className="cam-tab-buttons">
                  <button className={camTab === 'overlay' ? 'active' : ''} onClick={() => setCamTab('overlay')}>Overlay</button>
                  <button className={camTab === 'heatmap' ? 'active' : ''} onClick={() => setCamTab('heatmap')}>Heatmap</button>
                  <button className={camTab === 'attention' ? 'active' : ''} onClick={() => setCamTab('attention')}>Attention</button>
                </div>
              </div>
              <div className="gradcam-image-container">
                {camTab === 'overlay' && <img src={gradcamData.overlay} alt="Grad-CAM Overlay" className="cam-img" />}
                {camTab === 'heatmap' && <img src={gradcamData.heatmap} alt="Grad-CAM Heatmap" className="cam-img" />}
                {camTab === 'attention' && <img src={gradcamData.attention_mask} alt="Attention Mask" className="cam-img" />}
              </div>
              <p className="cam-disclaimer">
                <Eye size={13} style={{ display: 'inline', marginRight: '4px' }} />
                <span>Regions that most influenced the visual classifier. Informational aid, not a diagnostic boundary.</span>
              </p>
            </div>
          )}

          {visualFeatures?.available && (
            <div className="visual-features-card">
              <h4><Activity size={18} /> Measured Image Visual Features</h4>
              <div className="feature-bars-list">
                <div className="f-bar-row">
                  <span>Pigmentation</span>
                  <div className="f-track"><div className="f-fill" style={{ width: `${Math.round((visualFeatures.pigmentation || 0) * 100)}%` }} /></div>
                  <span>{Math.round((visualFeatures.pigmentation || 0) * 100)}%</span>
                </div>
                <div className="f-bar-row">
                  <span>Erythema (Redness)</span>
                  <div className="f-track"><div className="f-fill redness" style={{ width: `${Math.round((visualFeatures.redness || 0) * 100)}%` }} /></div>
                  <span>{Math.round((visualFeatures.redness || 0) * 100)}%</span>
                </div>
                <div className="f-bar-row">
                  <span>Surface Scaling</span>
                  <div className="f-track"><div className="f-fill scaling" style={{ width: `${Math.round((visualFeatures.scaling || 0) * 100)}%` }} /></div>
                  <span>{Math.round((visualFeatures.scaling || 0) * 100)}%</span>
                </div>
                <div className="f-bar-row">
                  <span>Border Irregularity</span>
                  <div className="f-track"><div className="f-fill irregularity" style={{ width: `${Math.round((visualFeatures.border_irregularity || 0) * 100)}%` }} /></div>
                  <span>{Math.round((visualFeatures.border_irregularity || 0) * 100)}%</span>
                </div>
                <div className="f-bar-row">
                  <span>Asymmetry</span>
                  <div className="f-track"><div className="f-fill ulceration" style={{ width: `${Math.round((visualFeatures.asymmetry || 0) * 100)}%` }} /></div>
                  <span>{Math.round((visualFeatures.asymmetry || 0) * 100)}%</span>
                </div>
              </div>
              <div className="feature-meta-chips">
                <span>Surface: <strong>{visualFeatures.surface_texture || 'smooth'}</strong></span>
                <span>Frame Area: <strong>{visualFeatures.lesion_area_pct ?? 0}%</strong></span>
              </div>
            </div>
          )}
        </div>
      )}

      {predictionExplanation && (
        <div className="prediction-explanation-card slide-up delay-2">
          <h4><Info size={18} /> Why This Assessment Ranked Highest</h4>
          <div className="rationale-grid">
            <div className="rationale-col supporting">
              <h5><Check size={16} color="#10b981" /> Supporting Factors</h5>
              <ul>
                {predictionExplanation.supporting?.map((item, i) => <li key={i}>{item}</li>)}
              </ul>
            </div>
            <div className="rationale-col opposing">
              <h5><X size={16} color="#ef4444" /> Opposing / Caveat Factors</h5>
              <ul>
                {predictionExplanation.opposing?.map((item, i) => <li key={i}>{item}</li>)}
              </ul>
            </div>
          </div>
        </div>
      )}

      {similarCases.length > 0 && (
        <div className="similar-cases-section slide-up delay-3">
          <h4><Grid size={18} /> Visually Similar Training Reference Cases (Cosine Similarity)</h4>
          <div className="similar-cases-grid">
            {similarCases.map((match, idx) => (
              <div className="similar-case-card" key={`${match.id}_${idx}`}>
                <div className="sim-badge">{match.similarity_pct}% Match</div>
                <h5>{match.disease}</h5>
                <span className="sim-conf">Ref ID: {match.id}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="results-header">
        <h2>Updated Differential Assessment</h2>
        <p className="text-muted">
          Combined visual ML classification and adaptive symptom responses yielded {conditions.length} ranked possibilities.
        </p>
      </div>

      <div className="results-list">
        {conditions.map((result, index) => (
          <div key={result.id} className={`result-card slide-up delay-${index + 1} ${expandedId === result.id ? 'expanded' : ''}`}>
            <div className="result-card-header" onClick={() => toggleExpand(result.id)}>
              <div className="result-title-group">
                <h3>{result.name}</h3>
                <div className="tags">
                  <span className={`severity-tag ${getSeverityClass(result.severity)}`}>
                    {result.severity} Severity
                  </span>
                </div>
              </div>

              <div className="result-confidence">
                <div className="confidence-circle">
                  <svg viewBox="0 0 36 36" className="circular-chart">
                    <path
                      className="circle-bg"
                      d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
                    />
                    <path
                      className="circle"
                      strokeDasharray={`${result.confidence}, 100`}
                      d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831"
                    />
                  </svg>
                  <span className="percentage">{result.confidence}%</span>
                </div>
                <button className="expand-btn">
                  {expandedId === result.id ? <ChevronUp size={20} /> : <ChevronDown size={20} />}
                </button>
              </div>
            </div>

            {expandedId === result.id && (
              <div className="result-details fade-in">
                <div className="detail-section">
                  <h4><Info size={18} /> Overview</h4>
                  <p>{result.explanation}</p>
                </div>

                <div className="detail-grid">
                  <div className="detail-section">
                    <h4><AlertCircle size={18} /> Precautions</h4>
                    <ul>
                      {result.precautions.map((item, i) => <li key={i}>{item}</li>)}
                    </ul>
                  </div>

                  <div className="detail-section">
                    <h4><CheckCircle size={18} /> General Skin Care</h4>
                    <ul>
                      {result.homecare.map((item, i) => <li key={i}>{item}</li>)}
                    </ul>
                  </div>
                </div>

                <div className="detail-section medication">
                  <h4>General OTC &amp; Clinical Notes</h4>
                  <ul>
                    {result.medication.map((item, i) => <li key={i}>{item}</li>)}
                  </ul>
                  <p className="text-xs text-muted mt-2">
                    *{resultsData.otcNote || 'Consult a clinician or pharmacist before starting any treatment.'}
                  </p>
                </div>
              </div>
            )}
          </div>
        ))}
      </div>

      {hasConsultation && (
        <div className="consult-summary-section slide-up delay-4">
          <button className="consult-summary-header" onClick={() => setConsultExpanded((v) => !v)}>
            <div className="consult-summary-title">
              <Info size={18} />
              <span>Adaptive Symptom Consultation Summary</span>
              <span className="consult-summary-badge">{consultationSummary.length} questions</span>
            </div>
            {consultExpanded ? <ChevronUp size={20} /> : <ChevronDown size={20} />}
          </button>

          {consultExpanded && (
            <div className="consult-summary-body fade-in">
              {finalReasoning && (
                <div className="consult-reasoning">
                  <p>
                    <CheckCircle size={15} style={{ display: 'inline', marginRight: '6px', color: '#10b981' }} />
                    <strong>Assessment Summary: </strong>{finalReasoning}
                  </p>
                </div>
              )}

              <div className="consult-rounds">
                {consultationSummary.map((round, idx) => (
                  <div className="consult-round-card" key={idx}>
                    <div className="consult-round-num">Q{idx + 1}</div>
                    <div className="consult-round-content">
                      <p className="consult-round-q">{round.question}</p>
                      {round.reason && (
                        <p className="consult-round-reason">
                          <span className="reason-label">Why asked:</span> {round.reason}
                        </p>
                      )}
                      <div className="consult-round-answer">
                        <CheckCircle size={13} color="#10b981" />
                        <span>{round.answer}</span>
                      </div>
                      {round.updated_probabilities && Object.keys(round.updated_probabilities).length > 0 && (
                        <div className="consult-prob-update">
                          {Object.entries(round.updated_probabilities)
                            .filter(([k]) => CLASS_DISPLAY[k])
                            .sort((a, b) => b[1] - a[1])
                            .slice(0, 3)
                            .map(([name, prob]) => (
                              <span className="prob-chip" key={name}>
                                {formatClassName(name)}: {Math.round(prob * 100)}%
                              </span>
                            ))}
                        </div>
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {hasSeriousCondition && (
        <div className="doctor-cta-card slide-up delay-4">
          <div className="cta-content">
            <h3>When to Consult a Dermatologist</h3>
            <p>
              Seek professional in-person evaluation for any changing, bleeding, painful, persistent, or uncertain skin lesion.
            </p>
          </div>
          <button className="btn btn-primary" onClick={() => navigate('/doctor')}>
            <MapPin size={20} /> Find Dermatologists Nearby
          </button>
        </div>
      )}

      <div className="results-footer slide-up delay-4" style={{ display: 'flex', gap: '1rem', justifyContent: 'center' }}>
        <button className="btn btn-outline" onClick={() => navigate('/upload')}>
          Scan Another Photo
        </button>
        <button className="btn btn-primary" onClick={() => navigate('/dashboard')}>
          View Dashboard
        </button>
      </div>
    </div>
  );
};

export default Results;
