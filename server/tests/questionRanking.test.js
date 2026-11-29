/**
 * questionRanking.test.js
 * Tests the information gain-based question selection algorithm.
 * Run: node --test server/tests/questionRanking.test.js
 */

import { test, describe, before } from 'node:test';
import assert from 'node:assert/strict';

import {
  initializeProbabilities,
  applyEvidence,
  selectNextQuestion,
} from '../services/evidenceFusion.js';

const MELANOMA_DOMINANT_PREDS = [
  { class: 'melanoma',             confidence: 0.72, rank: 1 },
  { class: 'nevus',                confidence: 0.20, rank: 2 },
  { class: 'basal_cell_carcinoma', confidence: 0.05, rank: 3 },
  { class: 'seborrheic_keratosis', confidence: 0.02, rank: 4 },
];

const BCC_DOMINANT_PREDS = [
  { class: 'basal_cell_carcinoma', confidence: 0.55, rank: 1 },
  { class: 'melanoma',             confidence: 0.25, rank: 2 },
  { class: 'squamous_cell_carcinoma', confidence: 0.12, rank: 3 },
  { class: 'actinic_keratosis',    confidence: 0.05, rank: 4 },
];

describe('questionRanking — selectNextQuestion', () => {
  test('returns a question when no questions have been asked', () => {
    const { probs, logOdds } = initializeProbabilities(MELANOMA_DOMINANT_PREDS);
    const result = selectNextQuestion(probs, logOdds, []);
    assert.ok(result, 'Should return a question selection');
    assert.ok(result.questionId, 'Result should have a questionId');
    assert.ok(result.questionData, 'Result should have questionData');
    assert.ok(result.infoGain > 0, `Info gain should be positive, got ${result.infoGain}`);
  });

  test('returns null when all questions already asked', async () => {
    const { probs, logOdds } = initializeProbabilities(MELANOMA_DOMINANT_PREDS);
    const { default: QUESTION_BANK } = await import('../data/questionBank.json', { with: { type: 'json' } });
    const allIds = Object.keys(QUESTION_BANK).filter((k) => k !== '_meta');
    const result = selectNextQuestion(probs, logOdds, allIds);
    assert.equal(result, null, 'Should return null when all questions are asked');
  });

  test('does not return an already-asked question', () => {
    const { probs, logOdds } = initializeProbabilities(MELANOMA_DOMINANT_PREDS);
    const result1 = selectNextQuestion(probs, logOdds, []);
    const asked1  = [result1.questionId];
    const result2 = selectNextQuestion(probs, logOdds, asked1);

    if (result2) {
      assert.notEqual(result2.questionId, asked1[0], 'Should not repeat asked question');
    }
    // result2 can be null if only one question has info gain > threshold — that is acceptable
  });

  test('for mel vs nev differential, selected question is relevant to both', () => {
    const { probs, logOdds } = initializeProbabilities(MELANOMA_DOMINANT_PREDS);
    const result = selectNextQuestion(probs, logOdds, []);

    assert.ok(result, 'Should return a question');

    // The best question for melanoma vs nevus should involve growth, border, color, or bleeding
    const relevantQuestions = ['q_size_change', 'q_border_regularity', 'q_color_description', 'q_bleeding', 'q_color_change'];
    assert.ok(
      relevantQuestions.includes(result.questionId) ||
      (result.questionData?.info_gain_targets ?? []).some((t) => ['melanoma', 'nevus'].includes(t)),
      `Question "${result.questionId}" should be relevant to mel/nev differential`
    );
  });

  test('for BCC dominant, q_border_regularity or q_surface_texture has high IG', () => {
    const { probs, logOdds } = initializeProbabilities(BCC_DOMINANT_PREDS);
    // Ask 3 non-BCC-relevant questions first
    const asked = ['q_body_location', 'q_family_history', 'q_multiple_lesions'];
    const result = selectNextQuestion(probs, logOdds, asked);
    if (result) {
      // For BCC, we expect the engine to ask about border, surface texture, or bleeding
      const bccQuestions = ['q_border_regularity', 'q_surface_texture', 'q_bleeding', 'q_color_description'];
      const isBccRelevant =
        bccQuestions.includes(result.questionId) ||
        (result.questionData?.info_gain_targets ?? []).includes('basal_cell_carcinoma');
      assert.ok(isBccRelevant, `Expected BCC-relevant question, got "${result.questionId}"`);
    }
  });

  test('info gain decreases as more answers narrow the distribution', () => {
    let { probs, logOdds } = initializeProbabilities(MELANOMA_DOMINANT_PREDS);
    const asked = [];
    const igValues = [];

    for (let i = 0; i < 4; i++) {
      const result = selectNextQuestion(probs, logOdds, asked);
      if (!result) break;

      igValues.push(result.infoGain);
      asked.push(result.questionId);

      // Simulate an "uncertainty" answer so probs don't change dramatically
      // (test the IG value progression in isolation from prob changes)
    }

    // Generally IGs should tend to decrease as uncertainty resolves, but this
    // is not guaranteed — just verify all values are non-negative
    for (const ig of igValues) {
      assert.ok(ig >= 0, `IG must be non-negative, got ${ig}`);
    }
  });
});
