import React, { useState, useRef } from 'react';
import { useNavigate } from 'react-router-dom';
import { UploadCloud, Camera, X, AlertCircle, ShieldAlert } from 'lucide-react';
import './Upload.css';

const SUPPORTED_CONDITIONS = [
  'Atopic Dermatitis',
  'Basal Cell Carcinoma',
  'Benign Keratosis',
  'Eczema',
  'Melanocytic Nevus',
  'Melanoma',
  'Psoriasis',
  'Seborrheic Keratosis',
  'Tinea (Fungal)',
  'Warts',
];

const Upload = () => {
  const [dragActive, setDragActive] = useState(false);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [selectedFile, setSelectedFile] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [error, setError] = useState('');
  const inputRef = useRef(null);
  const navigate = useNavigate();

  const handleDrag = (e) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  };

  const processFile = (file) => {
    if (!file) return;
    if (!file.type.match('image.*')) {
      setError('Please select a valid image file (JPG, PNG, or WebP).');
      return;
    }
    setError('');
    setSelectedFile(file);
    const reader = new FileReader();
    reader.onload = (e) => {
      setPreviewUrl(e.target.result);
    };
    reader.readAsDataURL(file);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      processFile(e.dataTransfer.files[0]);
    }
  };

  const handleChange = (e) => {
    e.preventDefault();
    if (e.target.files && e.target.files[0]) {
      processFile(e.target.files[0]);
    }
  };

  const clearPreview = () => {
    setPreviewUrl(null);
    setSelectedFile(null);
    setError('');
    if (inputRef.current) inputRef.current.value = '';
  };

  const handleContinue = async () => {
    if (!selectedFile) return;
    setIsUploading(true);
    setError('');
    try {
      const formData = new FormData();
      formData.append('image', selectedFile);

      const guestSession = localStorage.getItem('guest_session_id') || '';
      const headers = {};
      if (guestSession) {
        headers['x-guest-session'] = guestSession;
      }

      const response = await fetch('/api/upload', {
        method: 'POST',
        headers,
        body: formData,
      });

      const result = await response.json();
      if (!response.ok || !result.success) {
        throw new Error(result.error || 'Failed to upload image');
      }

      sessionStorage.setItem('scan_uploadId', result.data.uploadId);
      sessionStorage.setItem('scan_imageUrl', result.data.imageUrl);
      if (previewUrl) {
        try {
          sessionStorage.setItem('scan_imagePreview', previewUrl);
        } catch {
          // Ignore storage quota if data URL is unusually large
        }
      }
      if (result.data.guestSessionId) {
        localStorage.setItem('guest_session_id', result.data.guestSessionId);
      }

      navigate('/consult');
    } catch (err) {
      setError(err.message || 'Error uploading image to server');
    } finally {
      setIsUploading(false);
    }
  };

  return (
    <div className="upload-page fade-in container">
      <div className="upload-header text-center">
        <h2>Upload Skin Photo</h2>
        <p className="text-muted">
          Upload a clear close-up photo for local ML analysis and an adaptive symptom check.
        </p>
      </div>

      <div className="upload-container">
        {error && (
          <div className="error-banner slide-up">
            <AlertCircle size={20} />
            <span>{error}</span>
          </div>
        )}

        {!previewUrl ? (
          <div
            className={`drop-zone ${dragActive ? 'active' : ''}`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
          >
            <input
              ref={inputRef}
              type="file"
              accept="image/*"
              onChange={handleChange}
              className="hidden-input"
              id="file-upload"
            />

            <UploadCloud size={48} className="drop-icon" />
            <h3>Drag & Drop your image here</h3>
            <p className="text-muted mb-6">or</p>

            <div className="upload-actions">
              <label htmlFor="file-upload" className="btn btn-outline">
                Choose File
              </label>
              <label htmlFor="file-upload" className="btn btn-primary">
                <Camera size={20} /> Open Camera
              </label>
            </div>
            <p className="text-muted mt-6 text-sm">Supported formats: JPG, PNG, WebP. Max size: 10MB.</p>
          </div>
        ) : (
          <div className="preview-container fade-in">
            <div className="preview-card">
              <button className="clear-btn" onClick={clearPreview} disabled={isUploading}>
                <X size={24} />
              </button>
              <img src={previewUrl} alt="Skin preview" className="preview-image" />
            </div>

            <div className="preview-actions slide-up">
              <button className="btn btn-outline" onClick={clearPreview} disabled={isUploading}>
                Retake
              </button>
              <button className="btn btn-primary" onClick={handleContinue} disabled={isUploading}>
                {isUploading ? 'Uploading...' : 'Analyze Photo'}
              </button>
            </div>
          </div>
        )}
      </div>

      <div className="upload-tips text-center mt-12">
        <h3>Supported Conditions (10-Class Local ML Model)</h3>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: '0.45rem', justifyContent: 'center', margin: '0.75rem 0 1.25rem' }}>
          {SUPPORTED_CONDITIONS.map((name) => (
            <span
              key={name}
              style={{
                fontSize: '0.78rem',
                padding: '0.25rem 0.65rem',
                borderRadius: '999px',
                background: 'rgba(99, 102, 241, 0.08)',
                border: '1px solid rgba(99, 102, 241, 0.2)',
                color: 'var(--text)',
              }}
            >
              {name}
            </span>
          ))}
        </div>

        <h3>Tips for a Good Photo</h3>
        <ul className="tips-list">
          <li>Ensure bright, even lighting (avoid harsh flash glare or deep shadows)</li>
          <li>Keep the camera steady and focused sharply on the skin lesion</li>
          <li>Center the affected area in the frame</li>
          <li>Remove hair, clothing, or jewelry obscuring the view</li>
        </ul>

        <p className="text-muted mt-6" style={{ fontSize: '0.82rem', display: 'inline-flex', alignItems: 'center', gap: '0.4rem' }}>
          <ShieldAlert size={14} /> Informational screening aid only — never a replacement for a dermatologist exam.
        </p>
      </div>
    </div>
  );
};

export default Upload;
