import React, { useState, useEffect } from 'react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { Shield, ArrowRight, User, AlertCircle } from 'lucide-react';
import './Auth.css';

const Auth = ({ onAuthChange }) => {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    const token = searchParams.get('token');
    const oauthError = searchParams.get('error');

    if (oauthError) {
      const messages = {
        oauth_disabled: 'Google sign-in is not configured on this server. You can continue as a guest.',
        oauth_failed: 'Google sign-in failed. Please try again or continue as a guest.',
      };
      setError(messages[oauthError] || 'Authentication failed. Please try again.');
      return;
    }

    if (token) {
      setIsLoading(true);
      localStorage.setItem('skincare_token', token);
      fetch('/api/auth/me', {
        headers: { Authorization: `Bearer ${token}` },
      })
        .then((res) => res.json())
        .then((data) => {
          if (data.success && data.data) {
            localStorage.setItem('skincare_user', JSON.stringify(data.data));
            if (onAuthChange) onAuthChange(data.data);
            navigate('/dashboard', { replace: true });
          } else {
            localStorage.removeItem('skincare_token');
            setError('Could not verify your session. Please sign in again.');
          }
        })
        .catch(() => {
          localStorage.removeItem('skincare_token');
          setError('Network error while verifying sign-in.');
        })
        .finally(() => setIsLoading(false));
    }
  }, [searchParams, navigate, onAuthChange]);

  const handleGoogleSignIn = () => {
    setIsLoading(true);
    setError('');
    window.location.href = '/api/auth/google';
  };

  const handleGuestSignIn = () => {
    navigate('/upload');
  };

  return (
    <div className="auth-page fade-in">
      <div className="auth-container">
        <div className="auth-card">
          <div className="auth-header">
            <Shield size={40} color="var(--primary)" className="auth-icon" />
            <h2>Welcome to SkinCare AI</h2>
            <p className="text-muted">Sign in with Google to save your scan history, or continue as a guest.</p>
          </div>

          {error && (
            <div
              role="alert"
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '0.5rem',
                padding: '0.75rem 1rem',
                marginBottom: '1rem',
                borderRadius: '8px',
                background: 'rgba(239, 68, 68, 0.1)',
                color: '#ef4444',
                fontSize: '0.9rem',
              }}
            >
              <AlertCircle size={18} style={{ flexShrink: 0 }} />
              <span>{error}</span>
            </div>
          )}

          <div className="auth-actions">
            <button
              className="btn btn-primary auth-btn"
              onClick={handleGoogleSignIn}
              disabled={isLoading}
            >
              {isLoading ? 'Connecting...' : 'Continue with Google'}
            </button>

            <div className="auth-divider">
              <span>or</span>
            </div>

            <button
              className="btn btn-outline auth-btn guest-btn"
              onClick={handleGuestSignIn}
              disabled={isLoading}
            >
              <User size={18} /> Continue as Guest <ArrowRight size={18} />
            </button>
          </div>

          <div className="auth-footer">
            <p className="text-muted">
              Educational screening aid only — not a substitute for professional medical diagnosis.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Auth;
