/**
 * contradictions.test.js
 * Tests contradiction detection in the consultation engine.
 * Run: node --test server/tests/contradictions.test.js
 */

import { test, describe } from 'node:test';
import assert from 'node:assert/strict';
import { detectContradictions } from '../services/evidenceFusion.js';

// Helper to build a mock round
const makeRound = (questionId, answer) => ({ questionId, answer, is_skipped: false, is_uncertain: false });

describe('detectContradictions', () => {
  test('returns no contradiction for consistent answers', () => {
    const rounds = [
      makeRound('q_size_change', 'Yes — growing rapidly (over weeks or a few months)'),
      makeRound('q_bleeding', 'Yes — it bleeds with minor contact'),
    ];
    const result = detectContradictions(rounds);
    assert.equal(result.hasContradiction, false);
  });

  test('detects same-question contradiction (rapid growth vs stable)', () => {
    // Simulate if the same question were somehow answered twice with contradictory answers
    const rounds = [
      makeRound('q_size_change', 'Yes — growing rapidly (over weeks or a few months)'),
      makeRound('q_size_change', 'No — stable for a long time'),
    ];
    const result = detectContradictions(rounds);
    // Since contradicts map includes "No — stable for a long time" as contradicting rapid growth
    assert.equal(result.hasContradiction, true, 'Should detect contradiction between rapid growth and stable');
    assert.ok(result.clarification, 'Should provide a clarification message');
  });

  test('detects contradiction: irregular border vs smooth border', () => {
    const rounds = [
      makeRound('q_border_regularity', 'Irregular, jagged, or notched edges'),
      makeRound('q_border_regularity', 'Smooth, well-defined round or oval shape'),
    ];
    const result = detectContradictions(rounds);
    assert.equal(result.hasContradiction, true);
  });

  test('no contradiction for an empty rounds array', () => {
    const result = detectContradictions([]);
    assert.equal(result.hasContradiction, false);
  });

  test('no contradiction for a single round', () => {
    const rounds = [makeRound('q_size_change', 'No — stable for a long time')];
    const result = detectContradictions(rounds);
    assert.equal(result.hasContradiction, false);
  });

  test('skipped rounds are ignored', () => {
    const rounds = [
      { questionId: 'q_size_change', answer: 'Yes — growing rapidly (over weeks or a few months)', is_skipped: false },
      { questionId: 'q_size_change', answer: '[skipped]', is_skipped: true },
    ];
    const result = detectContradictions(rounds);
    assert.equal(result.hasContradiction, false, 'Skipped answers should not count as contradictions');
  });

  test('returns pair information when contradiction found', () => {
    const rounds = [
      makeRound('q_size_change', 'Yes — growing rapidly (over weeks or a few months)'),
      makeRound('q_size_change', 'No — stable for a long time'),
    ];
    const result = detectContradictions(rounds);
    if (result.hasContradiction) {
      assert.ok(result.pair?.q1, 'pair.q1 should be set');
      assert.ok(result.pair?.a1, 'pair.a1 should be set');
    }
  });
});
