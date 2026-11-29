import { Router } from 'express';
import { apiLimiter } from '../middleware/rateLimiter.js';
import { findNearbyDermatologists } from '../services/doctorService.js';
import { isValidCoordinates } from '../utils/sanitizer.js';

const router = Router();

/**
 * @route   GET /api/doctors
 * @desc    Find nearby dermatologists
 * @query   lat (required), lng (required), radius (optional, meters, default 10000)
 */
router.get('/', apiLimiter, async (req, res, next) => {
  try {
    const { lat, lng, radius } = req.query;

    if (!lat || !lng) {
      return res.status(400).json({
        success: false,
        error: 'Latitude (lat) and longitude (lng) query parameters are required.',
      });
    }

    if (!isValidCoordinates(lat, lng)) {
      return res.status(400).json({
        success: false,
        error: 'Invalid coordinates. Latitude must be -90..90, longitude -180..180.',
      });
    }

    const radiusMeters = Math.min(
      Math.max(parseInt(radius) || 10000, 1000),
      50000 // cap at 50 km
    );

    const doctors = await findNearbyDermatologists(
      parseFloat(lat),
      parseFloat(lng),
      radiusMeters
    );

    res.json({
      success: true,
      data: {
        doctors,
        count: doctors.length,
        searchRadius: radiusMeters,
      },
    });
  } catch (err) {
    next(err);
  }
});

export default router;
