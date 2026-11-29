import validator from 'validator';

/**
 * Deep-sanitize a value (string, object, or array) to prevent injection attacks.
 */
export const sanitize = (value) => {
  if (typeof value === 'string') {
    return validator.escape(validator.trim(value));
  }
  if (Array.isArray(value)) {
    return value.map(sanitize);
  }
  if (value !== null && typeof value === 'object') {
    const clean = {};
    for (const [k, v] of Object.entries(value)) {
      // Strip keys starting with $ to prevent NoSQL injection
      if (k.startsWith('$')) continue;
      clean[k] = sanitize(v);
    }
    return clean;
  }
  return value;
};

/**
 * Validate that a string looks like a real coordinate pair.
 */
export const isValidCoordinates = (lat, lng) => {
  const la = parseFloat(lat);
  const ln = parseFloat(lng);
  return (
    !Number.isNaN(la) &&
    !Number.isNaN(ln) &&
    la >= -90 &&
    la <= 90 &&
    ln >= -180 &&
    ln <= 180
  );
};
