import multer from 'multer';
import { ALLOWED_IMAGE_TYPES, MAX_IMAGE_SIZE_BYTES } from '../utils/constants.js';

/**
 * Multer configured with memory storage (buffer) for streaming to Cloudinary.
 * Validates file type and enforces size limits.
 */
const upload = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: MAX_IMAGE_SIZE_BYTES,
  },
  fileFilter: (_req, file, cb) => {
    if (ALLOWED_IMAGE_TYPES.includes(file.mimetype)) {
      cb(null, true);
    } else {
      cb(
        new Error(
          `Invalid file type "${file.mimetype}". Allowed: ${ALLOWED_IMAGE_TYPES.join(', ')}`
        ),
        false
      );
    }
  },
});

export default upload;
