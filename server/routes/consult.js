/**
 * consult.js — Local ML + Bayesian Adaptive Consultation Routes
 * ==============================================================
 * Endpoints:
 *   GET  /api/analyze/model-info       → Supported classes & measured ML metrics
 *   POST /api/analyze/classify         → Run local PyTorch classifier + init session
 *   POST /api/analyze/consult/start    → Select Q1 via info gain
 *   POST /api/analyze/consult/next     → Apply evidence / skip, check stop, select next Q
 *   POST /api/analyze/consult/finalize → Build calibrated differential + audit trail
 */

import { Router } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { createRequire } from 'module';

import { heavyLimiter, apiLimiter } from '../middleware/rateLimiter.js';
import Upload from '../models/Upload.js';
import Diagnosis from '../models/Diagnosis.js';
import ConsultSession from '../models/ConsultSession.js';
import { runInference } from '../services/aiService.js';
import { generateQuestionExplanation, generateFinalNarrative } from '../services/consultService.js';
import {
  initializeProbabilities,
  applyEvidence,
  selectNextQuestion,
  checkStopConditions,
  detectContradictions,
  assessSafetyFlags,
  computeRiskScore,
  buildFinalDiagnosis,
  detectUnknownDisease,
  computeMultiTierUncertainty,
  buildPredictionExplanation,
  getSupportedMlClasses,
} from '../services/evidenceFusion.js';
import { sanitize } from '../utils/sanitizer.js';
import logger from '../utils/logger.js';
import consultLogger from '../utils/consultLogger.js';
import { MEDICAL_DISCLAIMER, OTC_ONLY_NOTE } from '../utils/constants.js';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const require = createRequire(import.meta.url);
const DISEASE_KB = require('../data/diseaseKnowledge.json');
const DISEASES = Object.fromEntries(
  Object.entries(DISEASE_KB).filter(([k]) => k !== '_meta')
);

const router = Router();

const checkOwnership = (req, doc) => {
  const userId = req.user?._id?.toString() || null;
  const guestSession = req.headers['x-guest-session'] || null;
  return (
    (userId && doc.userId?.toString() === userId) ||
    (!userId && doc.guestSessionId === guestSession)
  );
};

const mapToObj = (m) => {
  if (!m) return {};
  if (m instanceof Map) return Object.fromEntries(m);
  if (typeof m.toObject === 'function') return m.toObject();
  return m;
};

const topDiseaseNames = (probs, kb, n = 3) => {
  return Object.entries(probs)
    .sort((a, b) => b[1] - a[1])
    .slice(0, n)
    .map(([id]) => kb[id]?.display_name ?? id.replace(/_/g, ' '));
};

// ════════════════════════════════════════════════════════════════
// GET /api/analyze/model-info
// ════════════════════════════════════════════════════════════════
router.get('/model-info', (_req, res) => {
  const mlDir = path.join(__dirname, '../ml');
  const metaPath = path.join(mlDir, 'model_metadata.json');
  const calPath = path.join(mlDir, 'calibration_temperature.json');

  let metadata = {};
  let calibration = {};
  try {
    if (fs.existsSync(metaPath)) metadata = JSON.parse(fs.readFileSync(metaPath, 'utf-8'));
    if (fs.existsSync(calPath)) calibration = JSON.parse(fs.readFileSync(calPath, 'utf-8'));
  } catch (err) {
    logger.warn(`Could not read ML metadata: ${err.message}`);
  }

  const supportedClasses = getSupportedMlClasses().map((id) => ({
    id,
    name: DISEASES[id]?.display_name ?? id.replace(/_/g, ' '),
    severity: DISEASES[id]?.severity ?? 'Mild',
  }));

  res.json({
    success: true,
    data: {
      supportedClasses,
      architecture: metadata.model_architecture || 'efficientnet_b3',
      top1Accuracy: metadata.top1_accuracy ?? null,
      top3Accuracy: metadata.top3_accuracy ?? null,
      macroF1: metadata.macro_f1 ?? null,
      totalTestSamples: metadata.total_test_samples ?? null,
      calibrated: calibration.skipped === false,
      calibrationTemperature: calibration.temperature ?? 1.0,
    },
  });
});

// ════════════════════════════════════════════════════════════════
// POST /api/analyze/classify
// ════════════════════════════════════════════════════════════════
router.post('/classify', heavyLimiter, async (req, res, next) => {
  try {
    const { uploadId } = req.body;
    if (!uploadId) return res.status(400).json({ success: false, error: 'uploadId is required.' });

    const uploadDoc = await Upload.findById(uploadId);
    if (!uploadDoc) return res.status(404).json({ success: false, error: 'Upload not found.' });
    if (!checkOwnership(req, uploadDoc)) return res.status(403).json({ success: false, error: 'Permission denied.' });

    const targetPath = uploadDoc.localFilePath && fs.existsSync(uploadDoc.localFilePath)
      ? uploadDoc.localFilePath
      : uploadDoc.imageUrl;

    logger.info(`Running local ML classifier for upload ${uploadId}`);
    let inferenceResult;
    try {
      inferenceResult = await runInference(targetPath);
    } catch (inferErr) {
      if (inferErr.name === 'ImageQualityError') {
        return res.status(422).json({
          success: false,
          error: inferErr.userMessage,
          imageQualityRejection: true,
          imageQualityIssue: inferErr.issue,
        });
      }
      throw inferErr;
    }

    const {
      predictions,
      confidence_tier: confidenceTier,
      image_quality_score: imageQualityScore,
      quality_metrics: qualityMetrics,
      quality_warnings: qualityWarnings,
      uncertainty,
      model_version: modelVersion,
      backbone,
      gradcam,
      visual_features: visualFeatures,
      similar_cases: similarCases,
      max_similarity: maxSimilarity,
      performance_ms: performanceMs,
    } = inferenceResult;

    const { probs: initProbs } = initializeProbabilities(predictions);

    const session = await ConsultSession.create({
      uploadId: uploadDoc._id,
      userId: uploadDoc.userId,
      guestSessionId: uploadDoc.guestSessionId,
      predictions,
      gradcam: gradcam ?? null,
      visualFeatures: visualFeatures ?? {},
      similarCases: similarCases ?? [],
      maxSimilarity: maxSimilarity ?? 0,
      performanceMs: performanceMs ?? {},
      imageQualityScore: imageQualityScore ?? null,
      qualityMetrics: qualityMetrics ?? {},
      qualityWarnings: qualityWarnings ?? [],
      classifierUncertainty: uncertainty ?? null,
      modelVersion: modelVersion ?? '2.0.0',
      backbone: backbone ?? 'efficientnet_b3',
      rounds: [],
      status: 'active',
      auditTrail: [
        {
          event: 'session_created',
          details: {
            topClass: predictions[0]?.class,
            topProb: predictions[0]?.probability,
            isUncertain: uncertainty?.is_uncertain ?? false,
          },
        },
      ],
    });

    uploadDoc.status = 'processing';
    await uploadDoc.save();

    consultLogger.session(
      `SESSION_CREATED: ${session._id} upload=${uploadId} top=${predictions[0]?.class}(${((predictions[0]?.probability ?? 0) * 100).toFixed(1)}%)`
    );

    const formattedPreds = predictions.map((p) => ({
      class: p.class,
      disease: p.disease || DISEASES[p.class]?.display_name || p.class.replace(/_/g, ' '),
      probability: p.probability,
      confidence: Math.round((p.probability ?? p.confidence ?? 0) * 100),
      confidence_label: p.confidence_label,
      rank: p.rank,
      reason: p.reason,
    }));

    return res.json({
      success: true,
      data: {
        sessionId: session._id.toString(),
        uploadedImageUrl: uploadDoc.imageUrl,
        predictions: formattedPreds,
        preliminaryPredictions: formattedPreds,
        confidenceTier,
        uncertainty: uncertainty ?? null,
        imageQuality: {
          score: imageQualityScore ?? null,
          metrics: qualityMetrics ?? {},
          warnings: qualityWarnings ?? [],
        },
        modelVersion: session.modelVersion,
        gradcam: gradcam ?? null,
        visualFeatures: visualFeatures ?? {},
        similarCases: similarCases ?? [],
        initialProbabilities: Object.fromEntries(
          Object.entries(initProbs).map(([k, v]) => [k, Math.round(v * 100)])
        ),
      },
    });
  } catch (err) {
    next(err);
  }
});

// ════════════════════════════════════════════════════════════════
// POST /api/analyze/consult/start
// ════════════════════════════════════════════════════════════════
router.post('/consult/start', apiLimiter, async (req, res, next) => {
  try {
    const { sessionId } = req.body;
    if (!sessionId) return res.status(400).json({ success: false, error: 'sessionId is required.' });

    const session = await ConsultSession.findById(sessionId);
    if (!session) return res.status(404).json({ success: false, error: 'Session not found.' });
    if (!checkOwnership(req, session)) return res.status(403).json({ success: false, error: 'Permission denied.' });
    if (session.status !== 'active') return res.status(400).json({ success: false, error: 'Session is no longer active.' });

    const { probs, logOdds } = initializeProbabilities(session.predictions);
    const selection = selectNextQuestion(probs, logOdds, [], session.visualFeatures);

    if (!selection) {
      session.startedAt = new Date();
      session.auditTrail.push({ event: 'no_question_selected', details: { reason: 'no_info_gain' } });
      await session.save();
      return res.json({
        success: true,
        data: { done: true, reason: 'no_informative_questions_available' },
      });
    }

    const { questionId, questionData, infoGain, targetDiseases } = selection;
    const competingNames = (targetDiseases ?? []).slice(0, 3).map(
      (d) => DISEASES[d]?.display_name ?? d.replace(/_/g, ' ')
    );

    const reason = await generateQuestionExplanation(
      questionId,
      questionData,
      probs,
      competingNames.length ? competingNames : topDiseaseNames(probs, DISEASES)
    );

    session.rounds.push({
      round: 0,
      question: questionData.text,
      questionId,
      reason,
      discriminates_between: competingNames,
      answer: null,
      probs_before: new Map(Object.entries(probs)),
      probs_after: null,
      info_gain: infoGain,
    });

    session.currentRound = 0;
    session.startedAt = new Date();
    session.auditTrail.push({ event: 'consultation_started', details: { firstQuestion: questionId, infoGain } });
    await session.save();

    return res.json({
      success: true,
      data: {
        round: 0,
        question: questionData.text,
        questionId,
        category: questionData.category ?? 'general',
        reason,
        discriminates_between: session.rounds[0].discriminates_between,
        answer_options: questionData.answer_options ?? [],
        answer_type: questionData.type ?? 'single',
        updated_probabilities: probs,
        total_max: 5,
      },
    });
  } catch (err) {
    logger.error(`consult/start error: ${err.message}`);
    next(err);
  }
});

// ════════════════════════════════════════════════════════════════
// POST /api/analyze/consult/next
// ════════════════════════════════════════════════════════════════
router.post('/consult/next', apiLimiter, async (req, res, next) => {
  try {
    const { sessionId, answer, skipped } = req.body;

    if (!sessionId) return res.status(400).json({ success: false, error: 'sessionId is required.' });
    if (!answer && !skipped) return res.status(400).json({ success: false, error: 'answer or skipped=true is required.' });

    const session = await ConsultSession.findById(sessionId);
    if (!session) return res.status(404).json({ success: false, error: 'Session not found.' });
    if (!checkOwnership(req, session)) return res.status(403).json({ success: false, error: 'Permission denied.' });
    if (session.status !== 'active') return res.status(400).json({ success: false, error: 'Session is complete.' });

    const currentRound = session.rounds[session.currentRound];
    if (!currentRound) return res.status(400).json({ success: false, error: 'No active round.' });

    const { probs: initProbs, logOdds: initLO } = initializeProbabilities(session.predictions);
    let currentProbs = { ...initProbs };
    let currentLogOdds = { ...initLO };

    const completedRounds = session.rounds.slice(0, session.currentRound);
    for (const r of completedRounds) {
      if (r.questionId && r.answer && !r.is_skipped && !r.is_uncertain) {
        const result = applyEvidence(currentLogOdds, r.questionId, r.answer);
        currentProbs = result.probs;
        currentLogOdds = result.logOdds;
      }
    }

    const probsBefore = { ...currentProbs };

    if (skipped) {
      currentRound.is_skipped = true;
      currentRound.answer = '[skipped]';
      currentRound.answeredAt = new Date();
      currentRound.probs_after = new Map(Object.entries(currentProbs));
      session.skippedCount = (session.skippedCount ?? 0) + 1;
      session.auditTrail.push({
        event: 'answer_skipped',
        details: { round: session.currentRound, questionId: currentRound.questionId },
      });
    } else {
      const sanitizedAnswer = sanitize(answer);
      const questionId = currentRound.questionId;
      const evidenceResult = applyEvidence(currentLogOdds, questionId, sanitizedAnswer);

      currentProbs = evidenceResult.probs;
      currentLogOdds = evidenceResult.logOdds;

      currentRound.answer = sanitizedAnswer;
      currentRound.probs_before = new Map(Object.entries(probsBefore));
      currentRound.probs_after = new Map(Object.entries(currentProbs));
      currentRound.evidence_delta = new Map(Object.entries(evidenceResult.delta));
      currentRound.is_uncertain = evidenceResult.isUncertain;
      currentRound.answeredAt = new Date();

      if (evidenceResult.isUncertain) {
        session.uncertainCount = (session.uncertainCount ?? 0) + 1;
      }
      if (evidenceResult.isRedFlag) {
        session.auditTrail.push({
          event: 'red_flag_triggered',
          details: { round: session.currentRound, questionId, answer: sanitizedAnswer, flagType: evidenceResult.redFlagType },
        });
      }
    }

    const allRoundsForCheck = session.rounds.map((r, i) =>
      i === session.currentRound ? { ...r.toObject?.() ?? r, answer: currentRound.answer } : r.toObject?.() ?? r
    );
    const contradiction = detectContradictions(allRoundsForCheck);
    if (contradiction.hasContradiction) {
      currentRound.triggered_contradiction = true;
      session.auditTrail.push({ event: 'contradiction_detected', details: contradiction.pair });
    }

    const answeredCount = session.rounds.filter((r) => r.answer && !r.is_skipped).length;
    const skippedCount = session.skippedCount ?? 0;

    const askedIds = session.rounds.map((r) => r.questionId).filter(Boolean);
    const nextSelection = selectNextQuestion(currentProbs, currentLogOdds, askedIds, session.visualFeatures);

    const stopCheck = checkStopConditions(
      currentProbs,
      answeredCount,
      skippedCount,
      nextSelection?.infoGain ?? null
    );

    if (stopCheck.shouldStop || !nextSelection) {
      const reason = stopCheck.reason ?? 'no_useful_question';
      session.stopReason = reason;
      session.auditTrail.push({ event: 'stop_condition_met', details: { reason } });
      await session.save();

      return res.json({
        success: true,
        data: {
          done: true,
          updated_probabilities: currentProbs,
          stopReason: reason,
          contradiction: contradiction.hasContradiction ? contradiction.clarification : null,
        },
      });
    }

    const { questionId: nextQId, questionData: nextQData, infoGain: nextIG, targetDiseases } = nextSelection;
    const competingNames = (targetDiseases ?? []).slice(0, 3).map(
      (d) => DISEASES[d]?.display_name ?? d.replace(/_/g, ' ')
    );

    const nextReason = await generateQuestionExplanation(
      nextQId,
      nextQData,
      currentProbs,
      competingNames.length ? competingNames : topDiseaseNames(currentProbs, DISEASES)
    );

    const nextRoundIndex = session.currentRound + 1;
    session.rounds.push({
      round: nextRoundIndex,
      question: nextQData.text,
      questionId: nextQId,
      reason: nextReason,
      discriminates_between: competingNames,
      answer: null,
      probs_before: new Map(Object.entries(currentProbs)),
      probs_after: null,
      info_gain: nextIG,
    });

    session.currentRound = nextRoundIndex;
    session.auditTrail.push({
      event: 'question_selected',
      details: { round: nextRoundIndex, questionId: nextQId, infoGain: nextIG },
    });
    await session.save();

    return res.json({
      success: true,
      data: {
        done: false,
        round: nextRoundIndex,
        question: nextQData.text,
        questionId: nextQId,
        category: nextQData.category ?? 'general',
        reason: nextReason,
        discriminates_between: session.rounds[nextRoundIndex].discriminates_between,
        answer_options: nextQData.answer_options ?? [],
        answer_type: nextQData.type ?? 'single',
        updated_probabilities: currentProbs,
        total_max: 5,
        contradiction: contradiction.hasContradiction ? contradiction.clarification : null,
      },
    });
  } catch (err) {
    logger.error(`consult/next error: ${err.message}`);
    next(err);
  }
});

// ════════════════════════════════════════════════════════════════
// POST /api/analyze/consult/finalize
// ════════════════════════════════════════════════════════════════
router.post('/consult/finalize', heavyLimiter, async (req, res, next) => {
  try {
    const { sessionId } = req.body;
    if (!sessionId) return res.status(400).json({ success: false, error: 'sessionId is required.' });

    const session = await ConsultSession.findById(sessionId);
    if (!session) return res.status(404).json({ success: false, error: 'Session not found.' });
    if (!checkOwnership(req, session)) return res.status(403).json({ success: false, error: 'Permission denied.' });

    const uploadDoc = await Upload.findById(session.uploadId);
    if (!uploadDoc) return res.status(404).json({ success: false, error: 'Upload not found.' });

    const { probs: initProbs, logOdds: initLO } = initializeProbabilities(session.predictions);
    let finalProbs = { ...initProbs };
    let finalLogOdds = { ...initLO };

    for (const r of session.rounds) {
      if (r.questionId && r.answer && !r.is_skipped && !r.is_uncertain) {
        const result = applyEvidence(finalLogOdds, r.questionId, r.answer);
        finalProbs = result.probs;
        finalLogOdds = result.logOdds;
      }
    }

    const roundsPlain = session.rounds.map((r) => r.toObject?.() ?? r);
    const answeredCount = roundsPlain.filter((r) => r.answer && !r.is_skipped).length;
    const safetyAssessment = assessSafetyFlags(roundsPlain);
    const { riskScore, riskReason } = computeRiskScore(finalProbs, safetyAssessment.redFlagsTriggered);

    const diagnosisResult = buildFinalDiagnosis(
      finalProbs,
      session.predictions,
      safetyAssessment.redFlagsTriggered,
      session.imageQualityScore ?? 1.0,
      answeredCount,
      session.uncertainCount ?? 0
    );

    const sortedFinal = Object.entries(finalProbs).sort((a, b) => b[1] - a[1]);
    const topDiseaseKey = sortedFinal[0]?.[0] ?? 'unknown';
    const topProb = sortedFinal[0]?.[1] ?? 0;
    const maxSim = session.maxSimilarity ?? 0.50;

    const openSetStatus = detectUnknownDisease(finalProbs, maxSim);
    const multiTierUncertainty = computeMultiTierUncertainty(
      topProb,
      maxSim,
      answeredCount,
      session.uncertainCount ?? 0,
      openSetStatus.isUnknown || Boolean(session.classifierUncertainty?.is_uncertain && answeredCount === 0)
    );

    const predictionExplanation = buildPredictionExplanation(
      topDiseaseKey,
      session.visualFeatures ?? {},
      roundsPlain
    );

    const finalReasoning = await generateFinalNarrative(
      diagnosisResult.conditions,
      roundsPlain,
      session.auditTrail,
      multiTierUncertainty
    );

    const consultationSummary = roundsPlain
      .filter((r) => r.answer && !r.is_skipped)
      .map((r) => ({
        question: r.question,
        answer: r.answer,
        reason: r.reason,
        discriminates_between: r.discriminates_between ?? [],
        probs_before: mapToObj(r.probs_before),
        probs_after: mapToObj(r.probs_after),
        evidence_delta: mapToObj(r.evidence_delta),
        info_gain: r.info_gain,
        is_uncertain: r.is_uncertain,
        triggered_contradiction: r.triggered_contradiction,
        updated_probabilities: mapToObj(r.probs_after),
      }));

    const isLowConf = multiTierUncertainty.tier === 'Low' || multiTierUncertainty.tier === 'Very Low';

    const diagnosis = await Diagnosis.create({
      uploadId: session.uploadId,
      userId: session.userId,
      guestSessionId: session.guestSessionId,
      conditions: diagnosisResult.conditions,
      overallSeverity: diagnosisResult.overallSeverity,
      consultDoctorFlag: diagnosisResult.consultDoctorFlag || safetyAssessment.safetyAlert || openSetStatus.isUnknown || isLowConf,
      lowConfidence: isLowConf,
      disclaimer: MEDICAL_DISCLAIMER,
      otcNote: OTC_ONLY_NOTE,
      rawAiResponse: JSON.stringify({
        predictions: session.predictions,
        finalProbs,
        rounds: consultationSummary,
        riskScore,
        safetyAlert: safetyAssessment.safetyAlert,
        redFlags: safetyAssessment.redFlagsTriggered,
        modelVersion: session.modelVersion,
        openSet: openSetStatus,
        uncertainty: multiTierUncertainty,
      }),
      isSimulated: false,
      aiError: null,
    });

    session.status = 'complete';
    session.diagnosisId = diagnosis._id;
    session.finalReasoning = finalReasoning;
    session.riskScore = riskScore;
    session.riskReason = riskReason;
    session.safetyAlert = safetyAssessment.safetyAlert;
    session.safetyMessage = safetyAssessment.alertMessage;
    session.redFlagsTriggered = safetyAssessment.redFlagsTriggered;
    session.openSet = openSetStatus;
    session.multiTierUncertainty = multiTierUncertainty;
    session.predictionExplanation = predictionExplanation;
    session.completedAt = new Date();
    session.auditTrail.push({
      event: 'session_finalized',
      details: {
        diagnosisId: diagnosis._id,
        riskScore,
        safetyAlert: safetyAssessment.safetyAlert,
        topCondition: diagnosisResult.conditions[0]?.name,
      },
    });
    await session.save();

    uploadDoc.status = 'completed';
    await uploadDoc.save();

    const preliminaryPredictions = (session.predictions || []).map((p) => ({
      class: p.class,
      disease: p.disease || DISEASES[p.class]?.display_name || p.class?.replace(/_/g, ' '),
      confidence: Math.round((p.probability ?? p.confidence ?? 0) * 100),
      confidence_label: p.confidence_label,
      rank: p.rank,
    }));

    return res.json({
      success: true,
      data: {
        diagnosisId: diagnosis._id,
        uploadedImageUrl: uploadDoc.imageUrl,
        preliminaryPredictions,
        conditions: diagnosis.conditions,
        overallSeverity: diagnosis.overallSeverity,
        consultDoctorFlag: diagnosis.consultDoctorFlag,
        lowConfidence: isLowConf,
        disclaimer: MEDICAL_DISCLAIMER,
        otcNote: OTC_ONLY_NOTE,
        isSimulated: false,
        aiError: null,
        modelVersion: session.modelVersion,
        backbone: session.backbone,
        imageQuality: {
          score: session.imageQualityScore,
          metrics: session.qualityMetrics,
          warnings: session.qualityWarnings,
        },
        classifierUncertainty: session.classifierUncertainty,
        consultationSummary,
        finalReasoning,
        riskScore,
        riskReason,
        safetyAlert: safetyAssessment.safetyAlert,
        safetyMessage: safetyAssessment.alertMessage,
        redFlagsTriggered: safetyAssessment.redFlagsTriggered,
        gradcam: session.gradcam,
        visualFeatures: session.visualFeatures,
        similarCases: session.similarCases,
        openSet: openSetStatus,
        multiTierUncertainty,
        predictionExplanation,
        performanceMs: session.performanceMs,
        finalProbabilities: Object.fromEntries(
          Object.entries(finalProbs).map(([k, v]) => [k, Math.round(v * 100)])
        ),
        createdAt: diagnosis.createdAt,
      },
    });
  } catch (err) {
    logger.error(`consult/finalize error: ${err.message}`);
    next(err);
  }
});

export default router;
