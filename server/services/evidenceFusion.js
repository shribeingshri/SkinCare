/**
 * evidenceFusion.js — Local Bayesian Evidence Fusion & Adaptive Question Engine
 * =============================================================================
 * Performs all clinical differential ranking, information-gain question selection,
 * contradiction checking, safety red-flag detection, and uncertainty quantification
 * locally without requiring any external LLM API.
 */

import { createRequire } from 'module';
import consultLogger from '../utils/consultLogger.js';

const require = createRequire(import.meta.url);
const DISEASE_KB = require('../data/diseaseKnowledge.json');
const QUESTION_BANK = require('../data/questionBank.json');

const DISEASES = Object.fromEntries(
  Object.entries(DISEASE_KB).filter(([k]) => k !== '_meta')
);
const QUESTIONS = Object.fromEntries(
  Object.entries(QUESTION_BANK).filter(([k]) => k !== '_meta')
);

const ML_SUPPORTED_DISEASES = Object.entries(DISEASES)
  .filter(([, meta]) => meta.ml_supported === true)
  .map(([k]) => k);

const CONFIG = {
  CONFIDENCE_THRESHOLD: 0.82,
  MAX_QUESTIONS: 5,
  MIN_INFO_GAIN: 0.008,
  MAX_SKIPS: 2,
  MODEL_VERSION: '2.0.0-adaptive',
};

// ═══════════════════════════════════════════════════════════════
// MATH PRIMITIVES
// ═══════════════════════════════════════════════════════════════

const logit = (p) => {
  const clamped = Math.min(0.9999, Math.max(0.0001, p));
  return Math.log(clamped / (1 - clamped));
};

const sigmoid = (x) => 1 / (1 + Math.exp(-x));

const normalize = (probs) => {
  const vals = Object.values(probs);
  const sum = vals.reduce((a, b) => a + b, 0);
  if (sum <= 0 || !isFinite(sum)) return probs;
  const result = {};
  for (const [d, p] of Object.entries(probs)) {
    result[d] = p / sum;
  }
  return result;
};

const entropy = (probs) => {
  return -Object.values(probs)
    .filter((p) => p > 0)
    .reduce((h, p) => h + p * Math.log2(p), 0);
};

const extractNumericProb = (pred) => {
  if (typeof pred?.probability === 'number' && isFinite(pred.probability)) {
    return pred.probability;
  }
  if (typeof pred?.confidence === 'number' && isFinite(pred.confidence)) {
    return pred.confidence > 1 ? pred.confidence / 100 : pred.confidence;
  }
  if (typeof pred?.confidence_pct === 'number' && isFinite(pred.confidence_pct)) {
    return pred.confidence_pct / 100;
  }
  return 0.01;
};

// Keep distinct classes distinct (never collapse benign_keratosis into seborrheic_keratosis).
const CLASS_ALIAS_MAP = {};

// ═══════════════════════════════════════════════════════════════
// STEP 1 — Initialize probabilities from classifier output
// ═══════════════════════════════════════════════════════════════

/**
 * Converts classifier predictions into a normalized probability distribution
 * and log-odds state. Active priors are seeded across the 10 ML-supported
 * diseases plus any legacy keys explicitly present in the input predictions.
 */
export const initializeProbabilities = (predictions = []) => {
  const probs = {};

  // Seed all KB diseases so downstream callers always see every KB key cleanly,
  // using a tiny prior for legacy non-ML entries and 0.005 for ML-supported ones.
  for (const [diseaseId, meta] of Object.entries(DISEASES)) {
    probs[diseaseId] = meta.ml_supported ? 0.005 : 0.0005;
  }

  for (const pred of predictions) {
    const rawKey = pred?.class;
    if (!rawKey) continue;
    const diseaseKey = CLASS_ALIAS_MAP[rawKey] || rawKey;
    if (DISEASES[diseaseKey]) {
      probs[diseaseKey] = Math.max(extractNumericProb(pred), 0.01);
    }
  }

  const normalized = normalize(probs);
  const logOdds = {};
  for (const [d, p] of Object.entries(normalized)) {
    logOdds[d] = logit(p);
  }

  consultLogger.fusion(`INIT: classifier→probs: ${formatProbs(normalized)}`);
  return { probs: normalized, logOdds };
};

// ═══════════════════════════════════════════════════════════════
// STEP 2 — Apply evidence from a patient answer
// ═══════════════════════════════════════════════════════════════

export const applyEvidence = (currentLogOdds, questionId, answer) => {
  const question = QUESTIONS[questionId];
  if (!question) {
    consultLogger.fusion(`WARN: unknown questionId "${questionId}" — no evidence applied`);
    const probs = {};
    for (const [d, lo] of Object.entries(currentLogOdds)) {
      probs[d] = sigmoid(lo);
    }
    return { probs: normalize(probs), logOdds: currentLogOdds, delta: {}, isUncertain: false, isRedFlag: false };
  }

  const isUncertain = question.uncertainty_tokens?.includes(answer) ?? false;
  const isRedFlag = question.red_flag_answers?.includes(answer) ?? false;
  const redFlagType = isRedFlag ? question.red_flag_type : null;
  const evidenceWeights = question.evidence?.[answer] ?? {};

  if (isUncertain) {
    const probs = {};
    for (const [d, lo] of Object.entries(currentLogOdds)) {
      probs[d] = sigmoid(lo);
    }
    consultLogger.fusion(`UNCERTAIN answer to "${questionId}" — no evidence applied`);
    return {
      probs: normalize(probs),
      logOdds: { ...currentLogOdds },
      delta: {},
      isUncertain: true,
      isRedFlag: false,
      redFlagType: null,
    };
  }

  const newLogOdds = { ...currentLogOdds };
  const delta = {};
  for (const [disease, weight] of Object.entries(evidenceWeights)) {
    if (newLogOdds[disease] !== undefined) {
      newLogOdds[disease] += weight;
      delta[disease] = weight;
    }
  }

  const rawProbs = {};
  for (const [d, lo] of Object.entries(newLogOdds)) {
    rawProbs[d] = sigmoid(lo);
  }
  const probs = normalize(rawProbs);

  consultLogger.fusion(
    `EVIDENCE: Q="${questionId}" A="${answer}" | delta=${JSON.stringify(delta)} | probs=${formatProbs(probs)}`
  );

  return { probs, logOdds: newLogOdds, delta, isUncertain: false, isRedFlag, redFlagType };
};

// ═══════════════════════════════════════════════════════════════
// STEP 3 — Select next question using Bayesian Information Gain
// ═══════════════════════════════════════════════════════════════

/**
 * Selects the single most informative next question for the current active
 * differential using Bayes-consistent expected entropy reduction:
 *   IG(q) = H(P) - E_{a ~ P(a)}[ H(P(. | a)) ]
 *
 * Questions with zero evidence overlap on the active differential (top diseases
 * with prob >= 0.03) are skipped so unrelated questions are never surfaced.
 */
export const selectNextQuestion = (
  currentProbs,
  currentLogOdds,
  askedQuestionIds = [],
  visualFeatures = null
) => {
  const H_before = entropy(currentProbs);

  // Active differential = top diseases above noise floor (or top 4)
  const sortedActive = Object.entries(currentProbs)
    .sort((a, b) => b[1] - a[1]);
  const activeDifferential = sortedActive
    .filter(([, p], idx) => idx < 2 || p >= 0.03)
    .slice(0, 5)
    .map(([d]) => d);
  const activeSet = new Set(activeDifferential);

  const candidates = [];

  for (const [qId, qData] of Object.entries(QUESTIONS)) {
    if (askedQuestionIds.includes(qId)) continue;

    const answerOptions = qData.answer_options ?? [];
    if (answerOptions.length === 0) continue;

    // Relevance filter: question must actively discriminate among current top candidates
    let hasActiveSignal = false;
    for (const option of answerOptions) {
      const ev = qData.evidence?.[option] ?? {};
      for (const [d, w] of Object.entries(ev)) {
        if (activeSet.has(d) && Math.abs(w) > 0) {
          hasActiveSignal = true;
          break;
        }
      }
      if (hasActiveSignal) break;
    }
    if (!hasActiveSignal) continue;

    // Compute Bayes-consistent option marginals P(a) = sum_d P(d) * P(a | d)
    const nonUncertainOpts = answerOptions.filter(
      (opt) => !(qData.uncertainty_tokens?.includes(opt))
    );

    const pOption = {};
    for (const opt of answerOptions) pOption[opt] = 0;

    for (const [d, pD] of Object.entries(currentProbs)) {
      if (pD < 0.001) continue;
      // Softmax over log-likelihood deltas for this disease across informative options
      const optScores = {};
      let sumExp = 0;
      for (const opt of nonUncertainOpts) {
        const w = qData.evidence?.[opt]?.[d] ?? 0;
        const val = Math.exp(w);
        optScores[opt] = val;
        sumExp += val;
      }
      for (const opt of answerOptions) {
        if (qData.uncertainty_tokens?.includes(opt)) {
          pOption[opt] += pD * 0.05; // small baseline chance user is unsure
        } else {
          const cond = sumExp > 0 ? optScores[opt] / sumExp : 1 / Math.max(nonUncertainOpts.length, 1);
          pOption[opt] += pD * 0.95 * cond;
        }
      }
    }

    const totalPOpt = Object.values(pOption).reduce((a, b) => a + b, 0) || 1;
    let expectedH = 0;

    for (const option of answerOptions) {
      const pOpt = pOption[option] / totalPOpt;
      const isUncertain = qData.uncertainty_tokens?.includes(option) ?? false;
      const evidenceWeights = qData.evidence?.[option] ?? {};

      const simLogOdds = { ...currentLogOdds };
      if (!isUncertain) {
        for (const [d, w] of Object.entries(evidenceWeights)) {
          if (simLogOdds[d] !== undefined) simLogOdds[d] += w;
        }
      }

      const rawSimProbs = {};
      for (const [d, lo] of Object.entries(simLogOdds)) {
        rawSimProbs[d] = sigmoid(lo);
      }
      const simProbs = normalize(rawSimProbs);
      expectedH += pOpt * entropy(simProbs);
    }

    const rawIG = Math.max(0, H_before - expectedH);

    // Gentle priority weighting (0.75 + 0.25*priority) so information gain dominates
    const priority = qData.priority_score ?? 0.6;
    let score = rawIG * (0.75 + 0.25 * priority);

    // Visual-feature relevance nudge when image evidence aligns with specific clinical checks
    if (visualFeatures?.available) {
      if (visualFeatures.scaling > 0.35 && ['q_silvery_scales', 'q_ring_shape', 'q_dry_cracked'].includes(qId)) {
        score *= 1.08;
      }
      if (visualFeatures.border_irregularity > 0.45 && ['q_border_regularity', 'q_size_change'].includes(qId)) {
        score *= 1.08;
      }
    }

    // Dynamic targets = active differential diseases that have non-zero weights on this question
    const targetDiseases = activeDifferential.filter((d) =>
      answerOptions.some((opt) => Math.abs(qData.evidence?.[opt]?.[d] ?? 0) > 0)
    );

    candidates.push({
      questionId: qId,
      questionData: qData,
      infoGain: score,
      rawIG,
      targetDiseases: targetDiseases.length > 0 ? targetDiseases : (qData.info_gain_targets ?? []).slice(0, 3),
    });
  }

  if (candidates.length === 0) {
    consultLogger.reasoning('QUESTION-SELECT: no remaining candidates');
    return null;
  }

  candidates.sort((a, b) => b.infoGain - a.infoGain);
  const best = candidates[0];

  if (best.infoGain < CONFIG.MIN_INFO_GAIN) {
    consultLogger.reasoning(`QUESTION-SELECT: best IG=${best.infoGain.toFixed(4)} below threshold`);
    return null;
  }

  consultLogger.reasoning(
    `QUESTION-SELECT: "${best.questionId}" IG=${best.infoGain.toFixed(4)} (raw=${best.rawIG.toFixed(4)}) targets=[${best.targetDiseases.join(',')}]`
  );

  return {
    questionId: best.questionId,
    questionData: best.questionData,
    infoGain: best.infoGain,
    rawIG: best.rawIG,
    targetDiseases: best.targetDiseases,
  };
};

// ═══════════════════════════════════════════════════════════════
// STEP 4 — Stop condition checker
// ═══════════════════════════════════════════════════════════════

export const checkStopConditions = (currentProbs, answeredCount, skippedCount, nextIG) => {
  const sorted = Object.entries(currentProbs).sort((a, b) => b[1] - a[1]);
  const topProb = sorted[0]?.[1] ?? 0;
  const topName = sorted[0]?.[0] ?? 'unknown';

  if (answeredCount >= CONFIG.MAX_QUESTIONS) {
    consultLogger.reasoning(`STOP: max questions (${CONFIG.MAX_QUESTIONS}) reached`);
    return { shouldStop: true, reason: 'max_questions' };
  }
  if (topProb >= CONFIG.CONFIDENCE_THRESHOLD) {
    consultLogger.reasoning(`STOP: high confidence ${(topProb * 100).toFixed(1)}% for ${topName}`);
    return { shouldStop: true, reason: 'high_confidence' };
  }
  if (nextIG === null || nextIG < CONFIG.MIN_INFO_GAIN) {
    consultLogger.reasoning(`STOP: no informative questions remaining (IG=${nextIG?.toFixed(4) ?? 'null'})`);
    return { shouldStop: true, reason: 'no_information_gain' };
  }
  if (skippedCount >= CONFIG.MAX_SKIPS) {
    consultLogger.reasoning(`STOP: max skips (${CONFIG.MAX_SKIPS}) reached`);
    return { shouldStop: true, reason: 'max_skips' };
  }

  return { shouldStop: false, reason: null };
};

// ═══════════════════════════════════════════════════════════════
// STEP 5 — Contradiction detection
// ═══════════════════════════════════════════════════════════════

export const detectContradictions = (rounds) => {
  const answered = rounds.filter((r) => r.answer && r.questionId);

  for (let i = 0; i < answered.length; i++) {
    const r1 = answered[i];
    const q1 = QUESTIONS[r1.questionId];
    if (!q1?.contradicts) continue;

    const contradictingAnswers = q1.contradicts[r1.answer];
    if (!contradictingAnswers || contradictingAnswers.length === 0) continue;

    for (let j = i + 1; j < answered.length; j++) {
      const r2 = answered[j];
      if (r2.questionId !== r1.questionId) continue;

      if (contradictingAnswers.includes(r2.answer)) {
        return {
          hasContradiction: true,
          pair: { q1: r1.questionId, a1: r1.answer, q2: r2.questionId, a2: r2.answer },
          clarification: `We noticed a possible inconsistency: you indicated "${r1.answer}" but also "${r2.answer}". Could you clarify?`,
        };
      }
    }

    for (let j = 0; j < answered.length; j++) {
      if (i === j) continue;
      const r2 = answered[j];
      const q2 = QUESTIONS[r2.questionId];
      if (!q2) continue;

      if (contradictingAnswers.includes(r2.answer) && r2.questionId !== r1.questionId) {
        const sameDimension = q1.info_gain_targets?.some((t) => q2.info_gain_targets?.includes(t));
        if (sameDimension) {
          return {
            hasContradiction: true,
            pair: { q1: r1.questionId, a1: r1.answer, q2: r2.questionId, a2: r2.answer },
            clarification: `We noticed your answers may be inconsistent: you mentioned "${r1.answer}" and "${r2.answer}".`,
          };
        }
      }
    }
  }

  return { hasContradiction: false };
};

// ═══════════════════════════════════════════════════════════════
// STEP 6 — Safety assessment
// ═══════════════════════════════════════════════════════════════

export const assessSafetyFlags = (rounds) => {
  const redFlagsTriggered = [];

  for (const round of rounds) {
    if (!round.questionId || !round.answer) continue;
    const q = QUESTIONS[round.questionId];
    if (!q) continue;

    if (q.red_flag_answers?.includes(round.answer) && q.red_flag_type) {
      redFlagsTriggered.push(q.red_flag_type);
    }
  }

  const uniqueFlags = [...new Set(redFlagsTriggered)];
  const safetyAlert =
    uniqueFlags.length >= 2 ||
    uniqueFlags.includes('rapid_growth') ||
    uniqueFlags.includes('ulceration');

  let alertMessage = null;
  if (safetyAlert) {
    alertMessage =
      'Your responses indicate warning features (' +
      uniqueFlags.map((f) => f.replace(/_/g, ' ')).join(', ') +
      ') that warrant prompt in-person evaluation by a dermatologist within 1–2 weeks regardless of confidence level.';
  }

  return { safetyAlert, redFlagsTriggered: uniqueFlags, alertMessage };
};

// ═══════════════════════════════════════════════════════════════
// STEP 7 — Risk score
// ═══════════════════════════════════════════════════════════════

export const computeRiskScore = (currentProbs, redFlagsTriggered = []) => {
  const sorted = Object.entries(currentProbs).sort((a, b) => b[1] - a[1]);
  const topId = sorted[0]?.[0];
  const topProb = sorted[0]?.[1] ?? 0;

  const topDisease = DISEASES[topId];
  const urgency = topDisease?.urgency ?? 'routine';
  const severity = topDisease?.severity ?? 'Mild';

  if (
    (urgency === 'urgent' && topProb >= 0.50) ||
    (redFlagsTriggered.includes('rapid_growth') && redFlagsTriggered.includes('bleeding')) ||
    redFlagsTriggered.includes('ulceration')
  ) {
    return {
      riskScore: 'URGENT',
      riskReason: `Warning features (${redFlagsTriggered.map((f) => f.replace(/_/g, ' ')).join(', ') || 'high-urgency presentation'}) combined with ${topDisease?.display_name ?? topId} warrant prompt specialist evaluation.`,
    };
  }

  if ((severity === 'Serious' && topProb >= 0.35) || redFlagsTriggered.length >= 2) {
    return {
      riskScore: 'HIGH',
      riskReason: `${topDisease?.display_name ?? topId} (${severity} severity) is the leading differential at ${(topProb * 100).toFixed(0)}% probability.`,
    };
  }

  if (severity === 'Moderate' || redFlagsTriggered.length === 1 || (urgency === 'soon' && topProb >= 0.30)) {
    return {
      riskScore: 'MODERATE',
      riskReason: `The leading differential has ${severity} severity and warrants a scheduled dermatologist review.`,
    };
  }

  return {
    riskScore: 'LOW',
    riskReason: 'The leading differential consists of lower-risk conditions. Monitor for changes and consult a clinician if symptoms persist or worsen.',
  };
};

// ═══════════════════════════════════════════════════════════════
// STEP 8 — Confidence calibration
// ═══════════════════════════════════════════════════════════════

export const calibrateConfidence = (
  visualConfidence,
  questionnaireProb,
  imageQuality = 1.0,
  answeredCount = 0,
  uncertainCount = 0
) => {
  const safeVisual = isFinite(visualConfidence) ? visualConfidence : 0;
  const safeQuest = isFinite(questionnaireProb) ? questionnaireProb : 0;

  const consistencyFactor = answeredCount > 0
    ? Math.max(0, 1 - (uncertainCount / answeredCount) * 0.5)
    : 1.0;
  const qualityFactor = Math.min(1.0, Math.max(0.0, imageQuality));

  const calibrated =
    0.50 * safeVisual +
    0.30 * safeQuest +
    0.10 * qualityFactor +
    0.10 * consistencyFactor;

  return Math.round(Math.min(95, Math.max(5, calibrated * 100)));
};

// ═══════════════════════════════════════════════════════════════
// STEP 9 — Build final ranked diagnosis
// ═══════════════════════════════════════════════════════════════

export const buildFinalDiagnosis = (
  finalProbs,
  predictions = [],
  redFlagsTriggered = [],
  imageQualityScore = 1.0,
  answeredCount = 0,
  uncertainCount = 0
) => {
  const visualConfMap = {};
  for (const p of predictions) {
    const key = CLASS_ALIAS_MAP[p.class] || p.class;
    visualConfMap[key] = extractNumericProb(p);
  }

  const ranked = Object.entries(finalProbs)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 5)
    .filter(([, prob]) => prob >= 0.03);

  const conditions = ranked.map(([diseaseId, fusedProb]) => {
    const kb = DISEASES[diseaseId];
    const visualConf = visualConfMap[diseaseId] ?? 0;
    const confidence = calibrateConfidence(
      visualConf,
      fusedProb,
      imageQualityScore,
      answeredCount,
      uncertainCount
    );

    return {
      classId: diseaseId,
      name: kb?.display_name ?? diseaseId.replace(/_/g, ' '),
      confidence,
      posteriorPct: Math.round(fusedProb * 100),
      severity: kb?.severity ?? 'Mild',
      explanation: kb?.explanation_template ?? '',
      precautions: kb?.precautions ?? [],
      homeCare: kb?.homeCare ?? [],
      otcMedications: kb?.otcMedications ?? [],
    };
  });

  if (conditions.length === 0) {
    return { conditions: [], overallSeverity: 'Mild', consultDoctorFlag: false };
  }

  const severityRank = { Mild: 0, Moderate: 1, Serious: 2 };
  const overallSeverity = conditions.reduce((worst, c) => {
    return severityRank[c.severity] > severityRank[worst] ? c.severity : worst;
  }, 'Mild');

  const consultDoctorFlag =
    overallSeverity === 'Serious' ||
    (overallSeverity === 'Moderate' && conditions[0].confidence >= 50) ||
    redFlagsTriggered.length >= 1;

  return { conditions, overallSeverity, consultDoctorFlag };
};

// ═══════════════════════════════════════════════════════════════
// STEP 10 — Open-set, Uncertainty & Clinical Rationale
// ═══════════════════════════════════════════════════════════════

const formatProbs = (probs) => {
  return Object.entries(probs)
    .sort((a, b) => b[1] - a[1])
    .slice(0, 4)
    .map(([d, p]) => `${d}:${(p * 100).toFixed(1)}%`)
    .join(', ');
};

export const getQuestion = (questionId) => QUESTIONS[questionId] ?? null;
export const getDisease = (diseaseId) => DISEASES[diseaseId] ?? null;
export const getAllDiseaseIds = () => Object.keys(DISEASES);
export const getSupportedMlClasses = () => [...ML_SUPPORTED_DISEASES];
export const getConfig = () => ({ ...CONFIG });

export const detectUnknownDisease = (probs, maxSimilarity = 0.50, H_val = null) => {
  const sorted = Object.entries(probs).sort((a, b) => b[1] - a[1]);
  const topProb = sorted[0]?.[1] ?? 0;
  const H = H_val !== null ? H_val : entropy(probs);
  const maxH = Math.log2(Math.max(Object.keys(probs).length, 2));
  const normH = maxH > 0 ? H / maxH : 0;

  const isUnknown = (topProb < 0.35 && maxSimilarity < 0.45 && H > 2.2) || (topProb < 0.25 && normH > 0.85);
  return {
    isUnknown,
    topProb,
    maxSimilarity,
    entropy: H,
    normalizedEntropy: Number(normH.toFixed(4)),
    message: isUnknown
      ? 'This condition does not sufficiently match any skin disease currently supported by SkinCare AI. An in-person clinical evaluation by a dermatologist is recommended.'
      : null,
  };
};

export const computeMultiTierUncertainty = (
  topProb,
  maxSim = 0.70,
  answeredCount = 0,
  uncertainCount = 0,
  isUnknown = false
) => {
  if (isUnknown) {
    return {
      tier: 'Very Low',
      scorePct: Math.round(topProb * 100),
      rationale:
        'Low classifier confidence, poor dataset embedding similarity, and high entropy indicate an unrecognized or out-of-distribution condition.',
    };
  }

  const baseScore = topProb * 0.65 + maxSim * 0.35;
  const penalty = uncertainCount * 0.05;
  const finalScore = Math.max(0.05, Math.min(0.95, baseScore - penalty));
  const scorePct = Math.round(finalScore * 100);

  let tier = 'Moderate';
  if (finalScore >= 0.82) tier = 'Very High';
  else if (finalScore >= 0.68) tier = 'High';
  else if (finalScore >= 0.50) tier = 'Moderate';
  else if (finalScore >= 0.35) tier = 'Low';
  else tier = 'Very Low';

  const rationaleParts = [
    `Top posterior probability: ${(topProb * 100).toFixed(1)}%`,
    `Reference embedding similarity: ${(maxSim * 100).toFixed(1)}%`,
    `Symptom questions answered: ${answeredCount}`,
  ];
  if (uncertainCount > 0) rationaleParts.push(`Uncertain responses: ${uncertainCount}`);

  return {
    tier,
    scorePct,
    rationale: `Confidence tier evaluated as ${tier}. Factors: ${rationaleParts.join('; ')}.`,
  };
};

export const buildPredictionExplanation = (topDiseaseKey, visualFeatures = {}, rounds = []) => {
  const kb = DISEASES[topDiseaseKey] || {};
  const supporting = [];
  const opposing = [];

  if (visualFeatures.border_irregularity > 0.60) {
    if (topDiseaseKey === 'melanoma') supporting.push('Irregular or notched lesion borders detected in image analysis');
    else opposing.push('Irregular border geometry observed');
  } else if (visualFeatures.border_irregularity > 0 && visualFeatures.border_irregularity < 0.40) {
    if (['melanocytic_nevus', 'nevus', 'seborrheic_keratosis'].includes(topDiseaseKey)) {
      supporting.push('Relatively smooth, regular lesion border');
    }
  }

  if (visualFeatures.redness > 0.45) {
    if (['atopic_dermatitis', 'eczema', 'psoriasis', 'tinea'].includes(topDiseaseKey)) {
      supporting.push('Noticeable skin erythema (redness) measured in ROI');
    }
  }

  if (visualFeatures.scaling > 0.35) {
    if (['psoriasis', 'eczema', 'atopic_dermatitis', 'tinea', 'benign_keratosis'].includes(topDiseaseKey)) {
      supporting.push('Textural scaling or surface flaking detected');
    }
  }

  if (visualFeatures.ulceration > 0.50) {
    if (['basal_cell_carcinoma', 'squamous_cell_carcinoma'].includes(topDiseaseKey)) {
      supporting.push('Ulceration or central crusting present');
    }
  } else if (topDiseaseKey === 'melanoma' || topDiseaseKey === 'basal_cell_carcinoma') {
    opposing.push('No active central ulceration or open sore observed');
  }

  for (const r of rounds) {
    if (!r.answer || r.is_uncertain) continue;
    if (r.questionId === 'q_size_change') {
      if (r.answer.includes('rapidly')) {
        if (['melanoma', 'squamous_cell_carcinoma', 'tinea'].includes(topDiseaseKey)) {
          supporting.push('Reported recent rapid growth or expansion');
        } else {
          opposing.push('Recent rapid growth reported (atypical for static benign lesions)');
        }
      } else if (r.answer.includes('stable')) {
        if (['melanocytic_nevus', 'nevus', 'seborrheic_keratosis', 'benign_keratosis'].includes(topDiseaseKey)) {
          supporting.push('Lesion has remained stable over a long period');
        } else {
          opposing.push('Long-term stability reported');
        }
      }
    }
    if (r.questionId === 'q_bleeding') {
      if (r.answer.includes('Yes')) {
        if (['basal_cell_carcinoma', 'melanoma', 'squamous_cell_carcinoma'].includes(topDiseaseKey)) {
          supporting.push('Easy bleeding or oozing reported');
        } else {
          opposing.push('Spontaneous or easy bleeding reported');
        }
      } else if (r.answer.includes('No') && topDiseaseKey === 'basal_cell_carcinoma') {
        opposing.push('No history of bleeding or oozing');
      }
    }
    if (r.questionId === 'q_ring_shape' && r.answer.includes('Yes') && topDiseaseKey === 'tinea') {
      supporting.push('Reported circular/ring-shaped border with central clearing');
    }
    if (r.questionId === 'q_silvery_scales' && r.answer.includes('silvery-white') && topDiseaseKey === 'psoriasis') {
      supporting.push('Reported thick well-demarcated plaques with silvery-white scales');
    }
    if (r.questionId === 'q_dry_cracked' && r.answer.includes('Yes') && ['eczema', 'atopic_dermatitis'].includes(topDiseaseKey)) {
      supporting.push('Reported dry, cracked, or irritated skin barrier symptoms');
    }
    if (r.questionId === 'q_wart_surface' && r.answer.includes('rough, grainy') && topDiseaseKey === 'warts') {
      supporting.push('Reported firm, rough, grainy papule characteristic of warts');
    }
    if (r.questionId === 'q_itching' && (r.answer.includes('persistently') || r.answer.includes('intensely'))) {
      if (['atopic_dermatitis', 'eczema', 'psoriasis', 'tinea'].includes(topDiseaseKey)) {
        supporting.push('Persistent localized itching reported');
      }
    }
  }

  if (supporting.length === 0) {
    supporting.push(`Visual pattern aligns with ${kb.display_name || topDiseaseKey.replace(/_/g, ' ')}`);
  }
  if (opposing.length === 0) {
    opposing.push('No major contradictory clinical symptoms reported');
  }

  return { supporting, opposing };
};
