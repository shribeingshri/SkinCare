import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { Clock, ChevronRight, PlusCircle, Activity } from 'lucide-react';
import './Dashboard.css';

const Dashboard = () => {
  const navigate = useNavigate();
  const [scanHistory, setScanHistory] = useState([]);

  useEffect(() => {
    try {
      const saved = localStorage.getItem('skincare_recent_scans');
      if (saved) {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed)) {
          setScanHistory(parsed);
        }
      }
    } catch {
      setScanHistory([]);
    }
  }, []);

  const getSeverityClass = (severity) => {
    switch (severity) {
      case 'Mild': return 'severity-low';
      case 'Moderate': return 'severity-medium';
      case 'Serious': return 'severity-high';
      default: return '';
    }
  };

  const openSavedResult = (scan) => {
    if (scan.fullResults) {
      sessionStorage.setItem('scan_results', JSON.stringify(scan.fullResults));
      navigate('/results');
    }
  };

  return (
    <div className="dashboard-page container fade-in">
      <div className="dashboard-header">
        <div>
          <h2>Your Dashboard</h2>
          <p className="text-muted">Review your recent skin assessments stored in this browser.</p>
        </div>
        <button className="btn btn-primary" onClick={() => navigate('/upload')}>
          <PlusCircle size={20} /> New Scan
        </button>
      </div>

      <div className="dashboard-stats slide-up">
        <div className="stat-card">
          <div className="stat-icon"><Activity size={24} color="var(--primary)" /></div>
          <div className="stat-info">
            <span className="stat-value">{scanHistory.length}</span>
            <span className="stat-label">Saved Scans</span>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-icon"><Clock size={24} color="var(--success)" /></div>
          <div className="stat-info">
            <span className="stat-value">{scanHistory[0]?.date || '—'}</span>
            <span className="stat-label">Last Scan</span>
          </div>
        </div>
      </div>

      <div className="history-section slide-up delay-1">
        <h3>Scan History</h3>

        {scanHistory.length === 0 ? (
          <div className="empty-state">
            <div className="empty-icon"><Activity size={48} /></div>
            <h4>No scans recorded yet</h4>
            <p className="text-muted">Upload a skin photo to run an ML assessment and adaptive consultation.</p>
            <button className="btn btn-primary mt-4" onClick={() => navigate('/upload')}>
              Start First Scan
            </button>
          </div>
        ) : (
          <div className="history-list">
            {scanHistory.map((scan) => (
              <div
                key={scan.id}
                className="history-card"
                onClick={() => openSavedResult(scan)}
                style={{ cursor: scan.fullResults ? 'pointer' : 'default' }}
              >
                {scan.thumbnail ? (
                  <img src={scan.thumbnail} alt="Scan thumbnail" className="scan-thumbnail" />
                ) : (
                  <div className="scan-thumbnail" style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', background: 'rgba(99,102,241,0.1)' }}>
                    <Activity size={22} color="var(--primary)" />
                  </div>
                )}

                <div className="scan-info">
                  <div className="scan-header">
                    <h4>{scan.condition}</h4>
                    <span className={`severity-tag ${getSeverityClass(scan.severity)}`}>
                      {scan.severity}
                    </span>
                  </div>
                  <div className="scan-meta">
                    <span>{scan.date}</span>
                    <span className="dot-separator">•</span>
                    <span>{scan.time}</span>
                    {scan.confidence != null && (
                      <>
                        <span className="dot-separator">•</span>
                        <span>{scan.confidence}% score</span>
                      </>
                    )}
                  </div>
                </div>

                <div className="scan-action">
                  <ChevronRight size={24} color="var(--text-muted)" />
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
};

export default Dashboard;
