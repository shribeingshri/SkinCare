import React from 'react';
import { BrowserRouter as Router, Routes, Route, Link } from 'react-router-dom';
import { Activity } from 'lucide-react';
import './App.css';

import Landing from './pages/Landing';
import Auth from './pages/Auth';
import Upload from './pages/Upload';
import AdaptiveConsult from './pages/AdaptiveConsult';
import Results from './pages/Results';
import Doctor from './pages/Doctor';
import Dashboard from './pages/Dashboard';

function App() {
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
              <Link to="/auth" className="btn btn-primary" style={{ padding: '0.5rem 1rem' }}>Sign In</Link>
            </nav>
          </div>
        </header>

        <main className="main-content">
          <Routes>
            <Route path="/" element={<Landing />} />
            <Route path="/auth" element={<Auth />} />
            <Route path="/upload" element={<Upload />} />
            <Route path="/consult" element={<AdaptiveConsult />} />
            <Route path="/results" element={<Results />} />
            <Route path="/doctor" element={<Doctor />} />
            <Route path="/dashboard" element={<Dashboard />} />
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
