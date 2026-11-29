/**
 * stopConditions.test.js
 * Tests all four stop condition variants.
 * Run: node --test server/tests/stopConditions.test.js
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { checkStopConditions, getConfig } from '../services/evidenceFusion.js';

const CONFIG = getConfig();

// Helper to build a probability map
const makeProbs = (topDisease, topProb) => {
  const diseases = ['melanoma', 'nevus', 'basal_cell_carcinoma', 'seborrheic_keratosis', 'actinic_keratosis', 'squamous_cell_carcinoma', 'dermatofibroma', 'vascular_lesion'];
  const remaining = (1 - topProb) / (diseases.length - 1);
  const probs = {};
  for (const d of diseases) {
    probs[d] = d === topDisease ? topProb : remaining;
  }
  return probs;
};

describe('checkStopConditions', () => {
  test('STOP: max questions reached', () => {
    const probs = makeProbs('melanoma', 0.60);
    const result = checkStopConditions(probs, CONFIG.MAX_QUESTIONS, 0, 0.05);
    assert.equal(result.shouldStop, true);
    assert.equal(result.reason, 'max_questions');
  });

  test('STOP: high confidence threshold exceeded', () => {
    // Probability above threshold (0.82 by default)
    const highConfProbs = makeProbs('melanoma', CONFIG.CONFIDENCE_THRESHOLD + 0.02);
    const result = checkStopConditions(highConfProbs, 2, 0, 0.05);
    assert.equal(result.shouldStop, true);
    assert.equal(result.reason, 'high_confidence');
  });

  test('STOP: no information gain remaining', () => {
    const probs = makeProbs('melanoma', 0.60);
    const result = checkStopConditions(probs, 2, 0, null);
    assert.equal(result.shouldStop, true);
    assert.equal(result.reason, 'no_information_gain');
  });

  test('STOP: IG below minimum threshold', () => {
    const probs = makeProbs('melanoma', 0.60);
    const result = checkStopConditions(probs, 2, 0, CONFIG.MIN_INFO_GAIN * 0.5); // below threshold
    assert.equal(result.shouldStop, true);
    assert.equal(result.reason, 'no_information_gain');
  });

  test('STOP: max skips reached', () => {
    const probs = makeProbs('melanoma', 0.60);
    const result = checkStopConditions(probs, 1, CONFIG.MAX_SKIPS, 0.05);
    assert.equal(result.shouldStop, true);
    assert.equal(result.reason, 'max_skips');
  });

  test('CONTINUE: within bounds (no stop condition met)', () => {
    const probs = makeProbs('melanoma', 0.55);
    // answeredCount=2, skippedCount=0, nextIG=0.05 (well above threshold)
    const result = checkStopConditions(probs, 2, 0, 0.05);
    assert.equal(result.shouldStop, false);
    assert.equal(result.reason, null);
  });

  test('CONTINUE: at exactly max-1 questions', () => {
    const probs = makeProbs('melanoma', 0.55);
    const result = checkStopConditions(probs, CONFIG.MAX_QUESTIONS - 1, 0, 0.05);
    assert.equal(result.shouldStop, false);
  });

  test('STOP: confidence exactly at threshold', () => {
    const probs  = makeProbs('melanoma', CONFIG.CONFIDENCE_THRESHOLD);
    const result = checkStopConditions(probs, 2, 0, 0.05);
    // At exactly threshold — should stop (>= comparison)
    assert.equal(result.shouldStop, true);
    assert.equal(result.reason, 'high_confidence');
  });

  test('max_questions takes priority over high_confidence', () => {
    // Both conditions met — max_questions is checked first
    const highConfProbs = makeProbs('melanoma', CONFIG.CONFIDENCE_THRESHOLD + 0.05);
    const result = checkStopConditions(highConfProbs, CONFIG.MAX_QUESTIONS, 0, 0.05);
    assert.equal(result.shouldStop, true);
    assert.equal(result.reason, 'max_questions', 'max_questions should take priority');
  });
});
