import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { Clock, ChevronRight, PlusCircle, Activity, Shield } from 'lucide-react';
import './Dashboard.css';

const Dashboard = ({ user }) => {
  const navigate = useNavigate();
  const [scanHistory, setScanHistory] = useState([]);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    const token = localStorage.getItem('skincare_token');
    if (!user || !token) {
      setScanHistory([]);
      return;
    }

    setLoading(true);
    fetch('/api/history', {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => (res.ok ? res.json() : Promise.reject()))
      .then((data) => {
        if (data.success && Array.isArray(data.data) && data.data.length > 0) {
          setScanHistory(data.data);
          return;
        }
        const saved = localStorage.getItem('skincare_recent_scans');
        const parsed = saved ? JSON.parse(saved) : [];
        setScanHistory(Array.isArray(parsed) ? parsed : []);
      })
      .catch(() => {
        try {
          const saved = localStorage.getItem('skincare_recent_scans');
          const parsed = saved ? JSON.parse(saved) : [];
          setScanHistory(Array.isArray(parsed) ? parsed : []);
        } catch {
          setScanHistory([]);
        }
      })
      .finally(() => setLoading(false));
  }, [user]);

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

  if (!user) {
    return (
      <div className="dashboard-page container fade-in">
        <div className="empty-state" style={{ marginTop: '3rem' }}>
          <div className="empty-icon"><Shield size={48} color="var(--primary)" /></div>
          <h3>Sign in to view your saved scan history</h3>
          <p className="text-muted">
            Your saved assessments and consultation records are protected. Sign in with Google to access your history, or run a guest scan.
          </p>
          <div style={{ display: 'flex', gap: '0.75rem', justifyContent: 'center', marginTop: '1.25rem' }}>
            <button className="btn btn-primary" onClick={() => navigate('/auth')}>
              Sign In
            </button>
            <button className="btn btn-outline" onClick={() => navigate('/upload')}>
              Continue as Guest
            </button>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="dashboard-page container fade-in">
      <div className="dashboard-header">
        <div>
          <h2>Your Dashboard</h2>
          <p className="text-muted">Review your saved skin assessments and consultation history.</p>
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
