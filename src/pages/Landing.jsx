import React, { useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { Shield, Zap, Search, ChevronRight } from 'lucide-react';
import './Landing.css';

const Landing = () => {
  const navigate = useNavigate();

  useEffect(() => {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach(entry => {
        if (entry.isIntersecting) {
          entry.target.classList.add('visible');
        }
      });
    }, { threshold: 0.1 });

    document.querySelectorAll('.animate-on-scroll').forEach(el => {
      observer.observe(el);
    });

    return () => observer.disconnect();
  }, []);

  return (
    <div className="landing-page fade-in">
      {/* Hero Section */}
      <section className="hero-section">
        <div className="container hero-container">
          <div className="hero-content">
            <div className="badge animate-on-scroll slide-up">AI-Powered Dermatology</div>
            <h1 className="hero-title animate-on-scroll slide-up delay-1">
              Understand Your Skin With Confidence.
            </h1>
            <p className="hero-subtitle animate-on-scroll slide-up delay-2">
              Fast, private, and intelligent skin condition analysis powered by advanced AI. Get insights in seconds and know when to consult a doctor.
            </p>
            <div className="hero-actions animate-on-scroll slide-up delay-3">
              <button className="btn btn-primary btn-lg" onClick={() => navigate('/upload')}>
                Start Analysis <ChevronRight size={20} />
              </button>
              <button className="btn btn-outline btn-lg" onClick={() => navigate('/auth')}>
                Sign In
              </button>
            </div>
          </div>
          <div className="hero-visual animate-on-scroll slide-up delay-4">
            <div className="abstract-shape shape-1"></div>
            <div className="abstract-shape shape-2"></div>
            <div className="glass-card">
              <div className="scan-line"></div>
              <Search size={48} color="var(--primary)" className="pulse-icon" />
            </div>
          </div>
        </div>
      </section>

      {/* How it Works */}
      <section className="steps-section">
        <div className="container">
          <div className="section-header animate-on-scroll slide-up">
            <h2>How It Works</h2>
            <p className="text-muted">Three simple steps to peace of mind</p>
          </div>
          <div className="steps-grid">
            <div className="step-card animate-on-scroll slide-up">
              <div className="step-icon"><Zap size={28} /></div>
              <h3>1. Upload Photo</h3>
              <p className="text-muted">Take a clear picture of your skin concern using your smartphone or computer.</p>
            </div>
            <div className="step-card animate-on-scroll slide-up delay-1">
              <div className="step-icon"><Search size={28} /></div>
              <h3>2. Answer Questions</h3>
              <p className="text-muted">Provide a brief history of your symptoms to help our AI refine its analysis.</p>
            </div>
            <div className="step-card animate-on-scroll slide-up delay-2">
              <div className="step-icon"><Shield size={28} /></div>
              <h3>3. Get Insights</h3>
              <p className="text-muted">Receive a detailed breakdown of possible conditions and recommended next steps.</p>
            </div>
          </div>
        </div>
      </section>

      {/* Trust Section */}
      <section className="trust-section">
        <div className="container trust-container animate-on-scroll slide-up">
          <div className="trust-content">
            <h2>Your Privacy is Our Priority</h2>
            <p>
              We employ strict, medical-grade security protocols. Your photos are analyzed instantly and are never shared or stored without your explicit consent.
            </p>
            <ul className="trust-list">
              <li><Shield size={20} color="var(--success)"/> End-to-end encryption</li>
              <li><Shield size={20} color="var(--success)"/> HIPAA compliant infrastructure</li>
              <li><Shield size={20} color="var(--success)"/> Option to use as Guest</li>
            </ul>
          </div>
        </div>
      </section>
    </div>
  );
};

export default Landing;
