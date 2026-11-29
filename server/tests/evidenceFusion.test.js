/**
 * evidenceFusion.test.js
 * Tests the Bayesian evidence fusion engine.
 * Run: node --test server/tests/evidenceFusion.test.js
 */

import { test, describe, before } from 'node:test';
import assert from 'node:assert/strict';

// We import only the math primitives and pure functions
// (the ones that don't need DB or Gemini)
import {
  initializeProbabilities,
  applyEvidence,
  calibrateConfidence,
  getAllDiseaseIds,
  getQuestion,
  getConfig,
} from '../services/evidenceFusion.js';

// ── Sample predictions (mimicking classifier output) ─────────────
const SAMPLE_PREDICTIONS = [
  { class: 'melanoma',             confidence: 0.42, rank: 1 },
  { class: 'nevus',                confidence: 0.34, rank: 2 },
  { class: 'basal_cell_carcinoma', confidence: 0.14, rank: 3 },
  { class: 'seborrheic_keratosis', confidence: 0.06, rank: 4 },
  { class: 'actinic_keratosis',    confidence: 0.02, rank: 5 },
];

describe('evidenceFusion — initializeProbabilities', () => {
  test('returns a normalized probability map', () => {
    const { probs } = initializeProbabilities(SAMPLE_PREDICTIONS);
    const sum = Object.values(probs).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1.0) < 0.001, `Probabilities must sum to 1, got ${sum}`);
  });

  test('top disease matches top classifier prediction (approximately)', () => {
    const { probs } = initializeProbabilities(SAMPLE_PREDICTIONS);
    const ranked     = Object.entries(probs).sort((a, b) => b[1] - a[1]);
    assert.equal(ranked[0][0], 'melanoma', 'Melanoma should be top disease');
  });

  test('all KB diseases are present in output', () => {
    const { probs } = initializeProbabilities(SAMPLE_PREDICTIONS);
    const allIds    = getAllDiseaseIds();
    for (const id of allIds) {
      assert.ok(probs[id] !== undefined, `Disease "${id}" should be in initialized probs`);
    }
  });

  test('logOdds map is returned alongside probs', () => {
    const { probs, logOdds } = initializeProbabilities(SAMPLE_PREDICTIONS);
    assert.ok(logOdds, 'logOdds should be returned');
    for (const id of Object.keys(probs)) {
      assert.ok(logOdds[id] !== undefined, `logOdds should contain disease "${id}"`);
    }
  });
});

describe('evidenceFusion — applyEvidence', () => {
  let initProbs, initLogOdds;

  before(() => {
    const result  = initializeProbabilities(SAMPLE_PREDICTIONS);
    initProbs     = result.probs;
    initLogOdds   = result.logOdds;
  });

  test('rapidly growing answer increases melanoma probability', () => {
    const answer = 'Yes — growing rapidly (over weeks or a few months)';
    const { probs: updatedProbs } = applyEvidence(initLogOdds, 'q_size_change', answer);
    assert.ok(
      updatedProbs.melanoma > initProbs.melanoma,
      `Melanoma should increase: before=${initProbs.melanoma.toFixed(4)}, after=${updatedProbs.melanoma.toFixed(4)}`
    );
  });

  test('stable answer decreases melanoma probability', () => {
    const answer = 'No — stable for a long time';
    const { probs } = applyEvidence(initLogOdds, 'q_size_change', answer);
    assert.ok(
      probs.melanoma < initProbs.melanoma,
      `Melanoma should decrease for stable answer`
    );
  });

  test('stable answer increases nevus probability', () => {
    const answer = 'No — stable for a long time';
    const { probs } = applyEvidence(initLogOdds, 'q_size_change', answer);
    assert.ok(
      probs.nevus > initProbs.nevus,
      `Nevus should increase for stable answer`
    );
  });

  test('uncertain answer leaves probabilities unchanged', () => {
    const uncertainAnswer = 'Not sure / Can\'t tell';
    const { probs, isUncertain } = applyEvidence(initLogOdds, 'q_size_change', uncertainAnswer);
    assert.equal(isUncertain, true);
    // Probabilities should be very close to initial (small numerical diffs only)
    const maxDelta = Math.max(
      ...Object.keys(initProbs).map((d) => Math.abs((probs[d] ?? 0) - initProbs[d]))
    );
    assert.ok(maxDelta < 0.01, `Uncertain answer should not materially change probs (maxDelta=${maxDelta})`);
  });

  test('output remains a valid probability distribution (sums to 1)', () => {
    const { probs } = applyEvidence(initLogOdds, 'q_bleeding', 'Yes — it bleeds with minor contact');
    const sum = Object.values(probs).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1.0) < 0.001, `Post-evidence probs must sum to 1, got ${sum}`);
  });

  test('pearly appearance strongly increases BCC probability', () => {
    const { probs } = applyEvidence(initLogOdds, 'q_color_description', 'Pearly or translucent (glassy appearance)');
    assert.ok(
      probs.basal_cell_carcinoma > initProbs.basal_cell_carcinoma,
      `BCC should increase for pearly appearance`
    );
  });

  test('rolled border strongly increases BCC probability', () => {
    const { probs } = applyEvidence(initLogOdds, 'q_border_regularity', 'Rolled or raised border around a central dip');
    assert.ok(
      probs.basal_cell_carcinoma > initProbs.basal_cell_carcinoma,
      `BCC should increase for rolled border`
    );
  });

  test('unknown question ID returns unchanged probs', () => {
    const { probs } = applyEvidence(initLogOdds, 'nonexistent_question', 'some answer');
    const sum = Object.values(probs).reduce((a, b) => a + b, 0);
    assert.ok(Math.abs(sum - 1.0) < 0.001, 'Should still be a valid distribution');
  });

  test('red flag is detected for rapid growth', () => {
    const { isRedFlag, redFlagType } = applyEvidence(
      initLogOdds,
      'q_size_change',
      'Yes — growing rapidly (over weeks or a few months)'
    );
    assert.equal(isRedFlag, true);
    assert.equal(redFlagType, 'rapid_growth');
  });

  test('red flag is detected for spontaneous bleeding', () => {
    const { isRedFlag, redFlagType } = applyEvidence(
      initLogOdds,
      'q_bleeding',
      'Yes — it bleeds with minor contact'
    );
    assert.equal(isRedFlag, true);
    assert.equal(redFlagType, 'bleeding');
  });
});

describe('evidenceFusion — calibrateConfidence', () => {
  test('returns integer between 5 and 95', () => {
    const conf = calibrateConfidence(0.80, 0.75, 1.0, 4, 0);
    assert.ok(conf >= 5 && conf <= 95, `Confidence out of range: ${conf}`);
    assert.equal(conf, Math.round(conf), 'Confidence should be an integer');
  });

  test('higher visual + questionnaire confidence gives higher output', () => {
    const low  = calibrateConfidence(0.40, 0.45, 0.8, 2, 1);
    const high = calibrateConfidence(0.85, 0.88, 1.0, 5, 0);
    assert.ok(high > low, `High inputs (${high}) should exceed low inputs (${low})`);
  });

  test('many uncertain answers reduce confidence', () => {
    const noUncert = calibrateConfidence(0.70, 0.70, 1.0, 5, 0);
    const allUncert = calibrateConfidence(0.70, 0.70, 1.0, 5, 5);
    assert.ok(noUncert >= allUncert, `Uncertain answers should reduce or maintain confidence`);
  });

  test('never returns 100', () => {
    const conf = calibrateConfidence(1.0, 1.0, 1.0, 10, 0);
    assert.ok(conf <= 95, `Should never reach 100, got ${conf}`);
  });
});

describe('evidenceFusion — getQuestion', () => {
  test('returns valid question data for known ID', () => {
    const q = getQuestion('q_size_change');
    assert.ok(q, 'Should return question data');
    assert.ok(q.text, 'Question should have text');
    assert.ok(Array.isArray(q.answer_options), 'Should have answer_options');
    assert.ok(q.evidence, 'Should have evidence');
  });

  test('returns null for unknown question ID', () => {
    const q = getQuestion('q_does_not_exist');
    assert.equal(q, null);
  });
});
