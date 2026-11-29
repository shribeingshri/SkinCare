/**
 * ConsultSession.js — Adaptive Consultation & X-CDSS Session Schema
 */

import mongoose from 'mongoose';

const roundSchema = new mongoose.Schema(
  {
    round: { type: Number, required: true },
    question: { type: String, required: true },
    questionId: { type: String, default: null },
    reason: { type: String, default: '' },
    discriminates_between: [String],
    answer: { type: String, default: null },
    probs_before: { type: Map, of: Number, default: null },
    probs_after: { type: Map, of: Number, default: null },
    info_gain: { type: Number, default: null },
    evidence_delta: { type: Map, of: Number, default: {} },
    is_skipped: { type: Boolean, default: false },
    is_uncertain: { type: Boolean, default: false },
    triggered_contradiction: { type: Boolean, default: false },
    answeredAt: { type: Date, default: null },
  },
  { _id: false }
);

const auditEventSchema = new mongoose.Schema(
  {
    ts: { type: Date, default: Date.now },
    event: { type: String, required: true },
    details: { type: mongoose.Schema.Types.Mixed, default: {} },
  },
  { _id: false }
);

const consultSessionSchema = new mongoose.Schema(
  {
    uploadId: {
      type: mongoose.Schema.Types.ObjectId,
      ref: 'Upload',
      required: true,
      index: true,
    },
    userId: { type: mongoose.Schema.Types.ObjectId, ref: 'User', default: null },
    guestSessionId: { type: String, default: null },

    predictions: [
      {
        class: String,
        disease: String,
        probability: Number,
        confidence: Number,
        confidence_label: String,
        confidence_pct: Number,
        rank: Number,
        _id: false,
      },
    ],

    imageQualityScore: { type: Number, default: null },
    qualityMetrics: { type: mongoose.Schema.Types.Mixed, default: {} },
    qualityWarnings: { type: [String], default: [] },
    classifierUncertainty: { type: mongoose.Schema.Types.Mixed, default: null },
    modelVersion: { type: String, default: null },
    backbone: { type: String, default: null },

    gradcam: { type: mongoose.Schema.Types.Mixed, default: null },
    visualFeatures: { type: mongoose.Schema.Types.Mixed, default: {} },
    similarCases: { type: [mongoose.Schema.Types.Mixed], default: [] },
    maxSimilarity: { type: Number, default: 0 },
    openSet: { type: mongoose.Schema.Types.Mixed, default: null },
    multiTierUncertainty: { type: mongoose.Schema.Types.Mixed, default: null },
    predictionExplanation: { type: mongoose.Schema.Types.Mixed, default: null },
    performanceMs: { type: mongoose.Schema.Types.Mixed, default: {} },

    rounds: [roundSchema],
    currentRound: { type: Number, default: 0 },
    skippedCount: { type: Number, default: 0 },
    uncertainCount: { type: Number, default: 0 },

    status: {
      type: String,
      enum: ['active', 'complete', 'error'],
      default: 'active',
    },

    diagnosisId: { type: mongoose.Schema.Types.ObjectId, ref: 'Diagnosis', default: null },
    finalReasoning: { type: String, default: null },
    riskScore: {
      type: String,
      enum: ['LOW', 'MODERATE', 'HIGH', 'URGENT', null],
      default: null,
    },
    riskReason: { type: String, default: null },
    safetyAlert: { type: Boolean, default: false },
    safetyMessage: { type: String, default: null },
    redFlagsTriggered: [String],
    stopReason: { type: String, default: null },
    auditTrail: [auditEventSchema],
    startedAt: { type: Date, default: null },
    completedAt: { type: Date, default: null },
  },
  { timestamps: true }
);

consultSessionSchema.virtual('durationSeconds').get(function () {
  if (this.startedAt && this.completedAt) {
    return Math.round((this.completedAt - this.startedAt) / 1000);
  }
  return null;
});

const ConsultSession = mongoose.model('ConsultSession', consultSessionSchema);
export default ConsultSession;
