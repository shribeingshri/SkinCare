import React, { useState, useEffect, useCallback, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { ArrowLeft, ArrowRight, Brain, CheckCircle, Lightbulb, AlertCircle, Loader, AlertTriangle } from 'lucide-react';
import './AdaptiveConsult.css';

const CLASS_NAMES = {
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

const humanName = (cls) => CLASS_NAMES[cls] || cls.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());

const CLASSIFY_STEPS = [
  'Validating & assessing image quality...',
  'Detecting skin & lesion region...',
  'Running local CNN classifier...',
  'Initializing adaptive question engine...',
];

const ConfidenceBar = ({ label, pct, rank = 3 }) => (
  <div className="pred-bar-row">
    <span className="pred-label">{label}</span>
    <div className="pred-bar-track">
      <div className={`pred-bar-fill rank-${rank}`} style={{ width: `${pct}%` }} />
    </div>
    <span className="pred-pct">{pct}%</span>
  </div>
);

const AdaptiveConsult = () => {
  const navigate = useNavigate();

  const [stage, setStage] = useState('classifying');
  const [classifyStep, setClassifyStep] = useState(0);

  const [predictions, setPredictions] = useState([]);
  const [uncertainty, setUncertainty] = useState(null);
  const [imagePreview, setImagePreview] = useState(() => sessionStorage.getItem('scan_imagePreview') || '');
  const [sessionId, setSessionId] = useState(null);

  const [currentQuestion, setCurrentQuestion] = useState(null);
  const [selectedAnswer, setSelectedAnswer] = useState('');
  const [freeText, setFreeText] = useState('');
  const [roundIndex, setRoundIndex] = useState(0);
  const [liveProbabilities, setLiveProbabilities] = useState({});
  const [isSubmitting, setIsSubmitting] = useState(false);
  const [completedRounds, setCompletedRounds] = useState([]);
  const [contradictionNotice, setContradictionNotice] = useState('');
  const [errorMsg, setErrorMsg] = useState('');

  const hasMounted = useRef(false);

  const finalizeConsultation = useCallback(async (sid) => {
    setStage('finalizing');
    setIsSubmitting(false);

    const guestSession = localStorage.getItem('guest_session_id') || '';
    try {
      const headers = { 'Content-Type': 'application/json' };
      if (guestSession) headers['x-guest-session'] = guestSession;

      const res = await fetch('/api/analyze/consult/finalize', {
        method: 'POST',
        headers,
        body: JSON.stringify({ sessionId: sid }),
      });
      const result = await res.json();

      if (!res.ok || !result.success) {
        setErrorMsg(result.error || 'Failed to generate final assessment.');
        setStage('error');
        return;
      }

      sessionStorage.setItem('scan_results', JSON.stringify(result.data));
      await new Promise((r) => setTimeout(r, 700));
      navigate('/results');
    } catch {
      setErrorMsg('Network error during finalization. Please try again.');
      setStage('error');
    }
  }, [navigate]);

  const startConsultation = useCallback(async (sid) => {
    const guestSession = localStorage.getItem('guest_session_id') || '';
    try {
      const headers = { 'Content-Type': 'application/json' };
      if (guestSession) headers['x-guest-session'] = guestSession;

      const res = await fetch('/api/analyze/consult/start', {
        method: 'POST',
        headers,
        body: JSON.stringify({ sessionId: sid }),
      });
      const result = await res.json();

      if (!res.ok || !result.success || result.data?.done) {
        await finalizeConsultation(sid);
        return;
      }

      if (result.data.updated_probabilities) {
        setLiveProbabilities(result.data.updated_probabilities);
      }
      setCurrentQuestion(result.data);
      setRoundIndex(0);
      setStage('questioning');
    } catch {
      await finalizeConsultation(sid);
    }
  }, [finalizeConsultation]);

  const runClassifier = useCallback(async () => {
    const uploadId = sessionStorage.getItem('scan_uploadId');
    if (!uploadId) {
      setErrorMsg('No uploaded image found. Please upload your image again.');
      setStage('error');
      return;
    }

    const guestSession = localStorage.getItem('guest_session_id') || '';
    const stepInterval = setInterval(() => {
      setClassifyStep((prev) => Math.min(prev + 1, CLASSIFY_STEPS.length - 1));
    }, 800);

    try {
      const headers = { 'Content-Type': 'application/json' };
      if (guestSession) headers['x-guest-session'] = guestSession;

      const res = await fetch('/api/analyze/classify', {
        method: 'POST',
        headers,
        body: JSON.stringify({ uploadId }),
      });

      const result = await res.json();
      clearInterval(stepInterval);

      if (!res.ok || !result.success) {
        setErrorMsg(result.error || 'Classification failed.');
        setStage('error');
        return;
      }

      const {
        sessionId: sid,
        predictions: preds,
        uncertainty: unc,
        uploadedImageUrl,
      } = result.data;

      setSessionId(sid);
      setPredictions(preds || []);
      setUncertainty(unc || null);
      if (uploadedImageUrl && !imagePreview) {
        setImagePreview(uploadedImageUrl);
      }
      sessionStorage.setItem('consult_session_id', sid);

      const initProbs = {};
      (preds || []).forEach((p) => {
        initProbs[p.class] = typeof p.probability === 'number' ? p.probability : p.confidence / 100;
      });
      setLiveProbabilities(initProbs);

      await new Promise((r) => setTimeout(r, 500));
      await startConsultation(sid);
    } catch (err) {
      clearInterval(stepInterval);
      setErrorMsg(err.message || 'An unexpected error occurred during classification.');
      setStage('error');
    }
  }, [startConsultation, imagePreview]);

  useEffect(() => {
    if (hasMounted.current) return;
    hasMounted.current = true;
    runClassifier();
  }, [runClassifier]);

  const submitTurn = useCallback(async ({ answer = null, skipped = false }) => {
    if (isSubmitting || !sessionId) return;
    setIsSubmitting(true);
    setContradictionNotice('');

    if (!skipped && answer && currentQuestion) {
      setCompletedRounds((prev) => [...prev, { question: currentQuestion.question, answer }]);
    }

    const guestSession = localStorage.getItem('guest_session_id') || '';
    try {
      const headers = { 'Content-Type': 'application/json' };
      if (guestSession) headers['x-guest-session'] = guestSession;

      const res = await fetch('/api/analyze/consult/next', {
        method: 'POST',
        headers,
        body: JSON.stringify(skipped ? { sessionId, skipped: true } : { sessionId, answer }),
      });
      const result = await res.json();

      if (!res.ok || !result.success) {
        await finalizeConsultation(sessionId);
        return;
      }

      const data = result.data;
      if (data.updated_probabilities && Object.keys(data.updated_probabilities).length > 0) {
        setLiveProbabilities(data.updated_probabilities);
      }
      if (data.contradiction) {
        setContradictionNotice(data.contradiction);
      }

      if (data.done) {
        await finalizeConsultation(sessionId);
      } else {
        setCurrentQuestion(data);
        setRoundIndex(data.round);
        setSelectedAnswer('');
        setFreeText('');
      }
    } catch {
      await finalizeConsultation(sessionId);
    } finally {
      setIsSubmitting(false);
    }
  }, [isSubmitting, sessionId, currentQuestion, finalizeConsultation]);

  const handleSubmitAnswer = () => {
    const answer = selectedAnswer || freeText.trim();
    if (!answer) return;
    submitTurn({ answer, skipped: false });
  };

  const handleSkipQuestion = () => submitTurn({ skipped: true });
  const handleFinishNow = () => finalizeConsultation(sessionId);

  const canProceed = Boolean(selectedAnswer || freeText.trim());

  const getLiveProbs = () => {
    const entries = Object.entries(liveProbabilities);
    if (entries.length > 0) {
      return entries
        .filter(([k]) => CLASS_NAMES[k])
        .sort((a, b) => b[1] - a[1])
        .slice(0, 3)
        .map(([k, prob]) => [humanName(k), prob]);
    }
    return predictions.slice(0, 3).map((p) => [humanName(p.class), p.confidence / 100]);
  };

  if (stage === 'classifying') {
    return (
      <div className="adaptive-consult-page fade-in">
        <div className="classify-stage">
          <div className="classify-scanner">
            <div className="classify-ring" />
            <div className="classify-ring" />
            <div className="classify-ring" />
            <div className="classify-scan-line" />
            <div className="classify-core">
              <Brain size={36} color="#6366f1" />
            </div>
          </div>
          <div>
            <h2>Analyzing Your Image</h2>
            <p style={{ marginTop: '0.4rem' }}>Our local ML pipeline is validating and classifying your skin photo.</p>
          </div>
          <div className="classify-steps">
            {CLASSIFY_STEPS.map((step, idx) => (
              <div
                key={idx}
                className={`classify-step ${idx === classifyStep ? 'active' : idx < classifyStep ? 'done' : ''}`}
              >
                <span className="step-dot" />
                {idx < classifyStep && <CheckCircle size={14} style={{ flexShrink: 0, color: '#10b981' }} />}
                {step}
              </div>
            ))}
          </div>
        </div>
      </div>
    );
  }

  if (stage === 'error') {
    return (
      <div className="adaptive-consult-page fade-in">
        <div className="consult-error">
          <AlertCircle size={40} color="#f87171" style={{ marginBottom: '0.75rem' }} />
          <h3>Image Could Not Be Analyzed</h3>
          <p>{errorMsg}</p>
          <button className="btn-continue-consult" onClick={() => navigate('/upload')}>
            Upload Another Photo
          </button>
        </div>
      </div>
    );
  }

  if (stage === 'finalizing') {
    return (
      <div className="adaptive-consult-page fade-in">
        <div className="finalizing-stage">
          <div className="finalizing-orb">
            <Brain size={48} color="white" />
          </div>
          <div>
            <h2>Synthesizing Your Assessment</h2>
            <p style={{ marginTop: '0.4rem' }}>
              Fusing visual ML probabilities with your adaptive symptom answers...
            </p>
          </div>
          {completedRounds.length > 0 && (
            <div className="finalizing-answers-recap">
              {completedRounds.map((r, i) => (
                <div className="recap-chip" key={i}>
                  <CheckCircle size={13} />
                  <div>
                    <div className="recap-chip-q">{r.question}</div>
                    <strong style={{ fontSize: '0.8rem' }}>{r.answer}</strong>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    );
  }

  const liveProbs = getLiveProbs();
  const progressPct = ((roundIndex + 1) / 5) * 100;

  return (
    <div className="adaptive-consult-page">
      <div className="question-stage">
        <div className="consult-progress-header">
          <button className="consult-back-btn" onClick={() => navigate('/upload')} title="Back to upload">
            <ArrowLeft size={18} />
          </button>
          <div className="consult-progress-bar-wrap">
            <div className="consult-progress-bar-fill" style={{ width: `${progressPct}%` }} />
          </div>
          <span className="consult-round-label">Question {roundIndex + 1} of up to 5</span>
        </div>

        {(liveProbs.length > 0 || imagePreview) && (
          <div className="live-confidence-panel slide-up">
            <div style={{ display: 'flex', gap: '1rem', alignItems: 'center' }}>
              {imagePreview && (
                <img
                  src={imagePreview}
                  alt="Uploaded skin area"
                  style={{ width: '64px', height: '64px', objectFit: 'cover', borderRadius: '10px', flexShrink: 0, border: '1px solid rgba(255,255,255,0.12)' }}
                />
              )}
              <div style={{ flex: 1 }}>
                <h4>Live Differential Ranking</h4>
                <div className="confidence-bars">
                  {liveProbs.map(([name, prob], idx) => (
                    <ConfidenceBar
                      key={name}
                      label={name}
                      pct={Math.round(prob * 100)}
                      rank={idx + 1}
                    />
                  ))}
                </div>
              </div>
            </div>
            {uncertainty?.is_uncertain && (
              <p style={{ marginTop: '0.65rem', fontSize: '0.8rem', color: '#fbbf24', display: 'flex', alignItems: 'center', gap: '0.4rem' }}>
                <AlertTriangle size={14} /> Visual signal is uncertain ({uncertainty.reason}). Follow-up questions help narrow this down.
              </p>
            )}
          </div>
        )}

        {contradictionNotice && (
          <div className="question-reason" style={{ borderColor: 'rgba(251, 191, 36, 0.4)', marginBottom: '0.75rem' }}>
            <AlertTriangle size={15} color="#fbbf24" />
            <p>{contradictionNotice}</p>
          </div>
        )}

        {currentQuestion && (
          <div className="question-card slide-up">
            <h2>{currentQuestion.question}</h2>

            {currentQuestion.reason && (
              <div className="question-reason">
                <Lightbulb size={15} className="question-reason-icon" />
                <p><strong>Why I'm asking:</strong> {currentQuestion.reason}</p>
              </div>
            )}

            {currentQuestion.discriminates_between?.length > 0 && (
              <div className="discriminates-wrap" style={{ marginBottom: '1.25rem' }}>
                {currentQuestion.discriminates_between.map((d, i) => (
                  <span className="discriminates-badge" key={i}>{d}</span>
                ))}
              </div>
            )}

            {currentQuestion.answer_options && currentQuestion.answer_options.length > 0 ? (
              <div className="options-list">
                {currentQuestion.answer_options.map((opt, idx) => {
                  const isSelected = selectedAnswer === opt;
                  return (
                    <button
                      key={idx}
                      className={`option-btn-adaptive ${isSelected ? 'selected' : ''}`}
                      onClick={() => {
                        setSelectedAnswer(opt);
                        setFreeText('');
                      }}
                      disabled={isSubmitting}
                    >
                      <span>{opt}</span>
                      <span className="option-check">
                        {isSelected && <CheckCircle size={14} color="white" />}
                      </span>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="free-text-wrap">
                <textarea
                  className="free-text-input"
                  placeholder="Describe in your own words..."
                  value={freeText}
                  onChange={(e) => {
                    setFreeText(e.target.value);
                    setSelectedAnswer('');
                  }}
                  disabled={isSubmitting}
                />
              </div>
            )}
          </div>
        )}

        <div className="question-actions slide-up">
          <div style={{ display: 'flex', gap: '0.6rem' }}>
            <button className="btn-skip" onClick={handleSkipQuestion} disabled={isSubmitting}>
              Skip Question
            </button>
            <button className="btn-skip" onClick={handleFinishNow} disabled={isSubmitting}>
              Finish &amp; View Results
            </button>
          </div>
          <button
            className="btn-continue-consult"
            onClick={handleSubmitAnswer}
            disabled={!canProceed || isSubmitting}
          >
            {isSubmitting ? (
              <>
                <Loader size={16} className="spin" /> Updating...
              </>
            ) : (
              <>
                Continue <ArrowRight size={16} />
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
};

export default AdaptiveConsult;
