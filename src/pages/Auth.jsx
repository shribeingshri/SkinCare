import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Shield, ArrowRight, User } from 'lucide-react';
import './Auth.css';

const Auth = () => {
  const navigate = useNavigate();
  const [isLoading, setIsLoading] = useState(false);

  const handleGoogleSignIn = () => {
    setIsLoading(true);
    // Simulate auth
    setTimeout(() => {
      navigate('/upload');
    }, 1000);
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
            <h2>Welcome to SkinGuard</h2>
            <p className="text-muted">Sign in securely to save your scan history or continue as a guest.</p>
          </div>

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
            >
              <User size={18} /> Continue as Guest <ArrowRight size={18} />
            </button>
          </div>

          <div className="auth-footer">
            <p className="text-muted">
              By continuing, you agree to our Terms of Service and Privacy Policy. 
              We never share your medical data.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default Auth;
