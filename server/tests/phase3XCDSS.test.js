/**
 * phase3XCDSS.test.js
 * Unit and integration tests for Phase 3 X-CDSS components:
 *   - Open-Set Unknown Disease Detection
 *   - Multi-Tier Uncertainty Estimation
 *   - Transparent Rationale Explanation Generation ("Why This Prediction")
 *   - Similarity Search & Visual Feature Integration
 *
 * Run: node --test server/tests/phase3XCDSS.test.js
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';

import {
  detectUnknownDisease,
  computeMultiTierUncertainty,
  buildPredictionExplanation,
  initializeProbabilities,
  applyEvidence,
} from '../services/evidenceFusion.js';

describe('Phase 3 — Open Set Recognition (Unknown Disease Detection)', () => {
  test('returns isUnknown: true for diffuse probabilities, low similarity, high entropy', () => {
    const diffuseProbs = {
      melanoma: 0.15,
      nevus: 0.15,
      basal_cell_carcinoma: 0.14,
      seborrheic_keratosis: 0.14,
      actinic_keratosis: 0.14,
      squamous_cell_carcinoma: 0.14,
      dermatofibroma: 0.07,
      vascular_lesion: 0.07,
    };
    const result = detectUnknownDisease(diffuseProbs, 0.38, 2.8);
    assert.equal(result.isUnknown, true);
    assert.ok(result.message.includes('not sufficiently match any skin disease'));
  });

  test('returns isUnknown: false for strong confidence and high similarity', () => {
    const confidentProbs = {
      melanoma: 0.85,
      nevus: 0.10,
      basal_cell_carcinoma: 0.05,
    };
    const result = detectUnknownDisease(confidentProbs, 0.92, 0.8);
    assert.equal(result.isUnknown, false);
    assert.equal(result.message, null);
  });
});

describe('Phase 3 — Multi-Tier Uncertainty Estimation', () => {
  test('evaluates Very High tier for high probability and high similarity', () => {
    const res = computeMultiTierUncertainty(0.90, 0.95, 4, 0, false);
    assert.equal(res.tier, 'Very High');
    assert.ok(res.scorePct >= 85);
  });

  test('evaluates Very Low tier for open-set unknown disease', () => {
    const res = computeMultiTierUncertainty(0.20, 0.30, 1, 2, true);
    assert.equal(res.tier, 'Very Low');
    assert.ok(res.rationale.includes('unrecognized or out-of-distribution'));
  });

  test('penalizes score when patient provides uncertain answers', () => {
    const resCertain = computeMultiTierUncertainty(0.70, 0.80, 3, 0, false);
    const resUncertain = computeMultiTierUncertainty(0.70, 0.80, 3, 3, false);
    assert.ok(resUncertain.scorePct < resCertain.scorePct);
  });
});

describe('Phase 3 — Transparent Rationale Generator ("Why This Prediction")', () => {
  test('generates supporting factors for irregular borders and rapid growth in melanoma', () => {
    const visualFeatures = { border_irregularity: 0.80, redness: 0.40, scaling: 0.20, ulceration: 0.10 };
    const rounds = [
      { questionId: 'q_size_change', answer: 'Yes — growing rapidly (over weeks or a few months)', is_uncertain: false },
    ];
    const rationale = buildPredictionExplanation('melanoma', visualFeatures, rounds);
    assert.ok(rationale.supporting.some((s) => s.includes('Irregular or notched lesion borders')));
    assert.ok(rationale.supporting.some((s) => s.includes('rapid growth')));
  });

  test('generates opposing factors when central ulceration is absent in BCC', () => {
    const visualFeatures = { border_irregularity: 0.30, redness: 0.30, scaling: 0.10, ulceration: 0.10 };
    const rounds = [
      { questionId: 'q_bleeding', answer: 'No — it has never bled', is_uncertain: false },
    ];
    const rationale = buildPredictionExplanation('basal_cell_carcinoma', visualFeatures, rounds);
    assert.ok(rationale.opposing.some((o) => o.includes('No active central ulceration')));
    assert.ok(rationale.opposing.some((o) => o.includes('No history of bleeding')));
  });
});
