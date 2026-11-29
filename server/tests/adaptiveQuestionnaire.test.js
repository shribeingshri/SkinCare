/**
 * adaptiveQuestionnaire.test.js
 * Verifies that the adaptive question engine dynamically selects condition-specific
 * questions across all 10 supported classes, updates rankings cleanly without NaNs,
 * and handles skips/stop conditions/red flags.
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';

import {
  initializeProbabilities,
  applyEvidence,
  selectNextQuestion,
  checkStopConditions,
  buildFinalDiagnosis,
} from '../services/evidenceFusion.js';

describe('Adaptive Questionnaire — Dynamic Condition-Specific Selection', () => {
  test('selects fungal/tinea questions when classifier leans tinea vs eczema', () => {
    const preds = [
      { class: 'tinea', probability: 0.48, rank: 1 },
      { class: 'eczema', probability: 0.36, rank: 2 },
      { class: 'psoriasis', probability: 0.10, rank: 3 },
      { class: 'atopic_dermatitis', probability: 0.04, rank: 4 },
      { class: 'warts', probability: 0.02, rank: 5 },
    ];
    const { probs, logOdds } = initializeProbabilities(preds);
    const q1 = selectNextQuestion(probs, logOdds, []);
    assert.ok(q1, 'Should select an initial question');
    assert.ok(
      ['q_ring_shape', 'q_moisture_exposure', 'q_silvery_scales', 'q_prior_treatment', 'q_spreading_border'].includes(q1.questionId),
      `Expected fungal/inflammatory question, got ${q1.questionId}`
    );
  });

  test('selects psoriasis/eczema questions when classifier leans psoriasis vs eczema', () => {
    const preds = [
      { class: 'psoriasis', probability: 0.45, rank: 1 },
      { class: 'eczema', probability: 0.38, rank: 2 },
      { class: 'atopic_dermatitis', probability: 0.12, rank: 3 },
    ];
    const { probs, logOdds } = initializeProbabilities(preds);
    const q1 = selectNextQuestion(probs, logOdds, []);
    assert.ok(q1);
    assert.ok(
      ['q_silvery_scales', 'q_dry_cracked', 'q_body_location', 'q_periodic_flares'].includes(q1.questionId),
      `Expected psoriasis/eczema discriminator, got ${q1.questionId}`
    );
  });

  test('selects wart/keratosis questions when classifier leans warts vs seborrheic_keratosis', () => {
    const preds = [
      { class: 'warts', probability: 0.50, rank: 1 },
      { class: 'seborrheic_keratosis', probability: 0.35, rank: 2 },
      { class: 'benign_keratosis', probability: 0.10, rank: 3 },
    ];
    const { probs, logOdds } = initializeProbabilities(preds);
    const q1 = selectNextQuestion(probs, logOdds, []);
    assert.ok(q1);
    assert.ok(
      ['q_wart_surface', 'q_stuck_on_appearance', 'q_surface_texture', 'q_itching'].includes(q1.questionId),
      `Expected wart/keratosis question, got ${q1.questionId}`
    );
  });

  test('selects neoplastic/ABCDE questions when classifier leans melanoma vs melanocytic_nevus', () => {
    const preds = [
      { class: 'melanoma', probability: 0.50, rank: 1 },
      { class: 'melanocytic_nevus', probability: 0.38, rank: 2 },
      { class: 'basal_cell_carcinoma', probability: 0.08, rank: 3 },
    ];
    const { probs, logOdds } = initializeProbabilities(preds);
    const q1 = selectNextQuestion(probs, logOdds, []);
    assert.ok(q1);
    assert.ok(
      ['q_size_change', 'q_border_regularity', 'q_color_description', 'q_bleeding'].includes(q1.questionId),
      `Expected melanoma/nevus ABCDE discriminator, got ${q1.questionId}`
    );
  });

  test('sequential answers dynamically shift ranking and produce zero NaNs', () => {
    const preds = [
      { class: 'eczema', probability: 0.45, rank: 1 },
      { class: 'tinea', probability: 0.40, rank: 2 },
      { class: 'psoriasis', probability: 0.10, rank: 3 },
    ];
    let { probs, logOdds } = initializeProbabilities(preds);
    const ev1 = applyEvidence(logOdds, 'q_ring_shape', 'Yes — clear ring or arc shape with scaly edge');
    probs = ev1.probs;
    logOdds = ev1.logOdds;

    const ev2 = applyEvidence(logOdds, 'q_prior_treatment', 'Worsened or spread after using hydrocortisone/steroid cream');
    probs = ev2.probs;
    logOdds = ev2.logOdds;

    for (const val of Object.values(probs)) {
      assert.ok(Number.isFinite(val), 'Probability must never be NaN/Infinity');
    }
    assert.ok(probs.tinea > probs.eczema, `Expected tinea (${probs.tinea}) > eczema (${probs.eczema}) after fungal answers`);

    const diag = buildFinalDiagnosis(probs, preds, [], 0.9, 2, 0);
    assert.equal(diag.conditions[0].classId, 'tinea');
    assert.ok(Number.isFinite(diag.conditions[0].confidence));
  });

  test('stops cleanly once confidence threshold or max skips reached', () => {
    const stopHigh = checkStopConditions({ melanoma: 0.85, melanocytic_nevus: 0.15 }, 2, 0, 0.05);
    assert.equal(stopHigh.shouldStop, true);
    assert.equal(stopHigh.reason, 'high_confidence');

    const stopSkip = checkStopConditions({ eczema: 0.5, tinea: 0.5 }, 1, 2, 0.05);
    assert.equal(stopSkip.shouldStop, true);
    assert.equal(stopSkip.reason, 'max_skips');
  });
});
