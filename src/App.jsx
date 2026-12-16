import React, { useState, useEffect } from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import { Activity, LogOut, User as UserIcon } from 'lucide-react';
import './App.css';

import Landing from './pages/Landing';
import Auth from './pages/Auth';
import Upload from './pages/Upload';
import AdaptiveConsult from './pages/AdaptiveConsult';
import Results from './pages/Results';
import Doctor from './pages/Doctor';
import Dashboard from './pages/Dashboard';

function App() {
  const [user, setUser] = useState(() => {
    try {
      const cached = localStorage.getItem('skincare_user');
      return cached ? JSON.parse(cached) : null;
    } catch {
      return null;
    }
  });

  useEffect(() => {
    const token = localStorage.getItem('skincare_token');
    if (!token) {
      setUser(null);
      return;
    }

    fetch('/api/auth/me', {
      headers: { Authorization: `Bearer ${token}` },
    })
      .then((res) => (res.ok ? res.json() : Promise.reject()))
      .then((data) => {
        if (data.success && data.data) {
          setUser(data.data);
          localStorage.setItem('skincare_user', JSON.stringify(data.data));
        } else {
          throw new Error('Invalid session');
        }
      })
      .catch(() => {
        localStorage.removeItem('skincare_token');
        localStorage.removeItem('skincare_user');
        setUser(null);
      });
  }, []);

  const handleSignOut = () => {
    localStorage.removeItem('skincare_token');
    localStorage.removeItem('skincare_user');
    setUser(null);
  };

  return (
    <Router>
      <div className="page-wrapper">
        <header className="app-header">
          <div className="container header-container">
            <Link to="/" className="logo">
              <Activity size={24} color="var(--primary)" />
              <span>SkinCare AI</span>
            </Link>
            <nav className="flex items-center gap-4" style={{ display: 'flex', alignItems: 'center' }}>
              <Link to="/upload" className="btn btn-ghost">Scan</Link>
              <Link to="/dashboard" className="btn btn-ghost">Dashboard</Link>
              {user ? (
                <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: '0.35rem', fontSize: '0.9rem', fontWeight: 500 }}>
                    <UserIcon size={16} />
                    {user.displayName || user.email}
                  </span>
                  <button
                    type="button"
                    className="btn btn-outline"
                    onClick={handleSignOut}
                    style={{ padding: '0.45rem 0.85rem', display: 'inline-flex', alignItems: 'center', gap: '0.35rem' }}
                  >
                    <LogOut size={15} /> Sign Out
                  </button>
                </div>
              ) : (
                <Link to="/auth" className="btn btn-primary" style={{ padding: '0.5rem 1rem' }}>Sign In</Link>
              )}
            </nav>
          </div>
        </header>

        <main className="main-content">
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route path="/auth" element={<Auth onAuthChange={setUser} />} />
            <Route path="/auth/callback" element={<Auth onAuthChange={setUser} />} />
            <Route path="/upload" element={<Upload />} />
            <Route path="/consult" element={<AdaptiveConsult />} />
            <Route path="/results" element={<Results />} />
            <Route path="/doctor" element={<Doctor />} />
            <Route path="/dashboard" element={<Dashboard user={user} />} />
          </Routes>
        </main>

        <footer className="app-footer">
          <div className="container footer-container">
            <p>&copy; {new Date().getFullYear()} SkinCare AI. For educational and informational use only. Not a substitute for professional medical diagnosis.</p>
          </div>
        </footer>
      </div>
    </Router>
  );
}

export default App;
