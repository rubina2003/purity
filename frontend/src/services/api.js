/**
 * Centralized HTTP client for the Purity Flask REST API.
 * Uses VITE_API_BASE_URL (defaulting to http://localhost:5000).
 * Never fabricates or mocks API responses.
 */

const rawBaseUrl = import.meta.env.VITE_API_BASE_URL || 'http://localhost:5000';
export const API_BASE_URL = rawBaseUrl.replace(/\/+$/, '');

export class ApiClientError extends Error {
  constructor(message, { status = 0, code = 'NETWORK_ERROR', details = null } = {}) {
    super(message);
    this.name = 'ApiClientError';
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

async function requestJson(path, options = {}) {
  const url = `${API_BASE_URL}${path}`;
  let response;

  try {
    response = await fetch(url, {
      ...options,
      headers: {
        Accept: 'application/json',
        ...(options.body ? { 'Content-Type': 'application/json' } : {}),
        ...(options.headers || {}),
      },
    });
  } catch (networkErr) {
    throw new ApiClientError(
      'Unable to reach the Purity backend server. Verify the Flask API is running.',
      {
        status: 0,
        code: 'BACKEND_UNREACHABLE',
        details: networkErr?.message || null,
      }
    );
  }

  let payload = null;
  try {
    payload = await response.json();
  } catch {
    throw new ApiClientError(
      `Received an unreadable response from ${path} (HTTP ${response.status}).`,
      {
        status: response.status,
        code: 'INVALID_SERVER_RESPONSE',
      }
    );
  }

  if (!response.ok || payload?.success === false) {
    // Special case: /api/health returns 503 with structured status payload
    if (path === '/api/health' && payload && typeof payload === 'object') {
      return { httpStatus: response.status, ...payload };
    }

    const errObj = payload?.error || {};
    throw new ApiClientError(
      errObj.message || `Request failed with HTTP status ${response.status}.`,
      {
        status: response.status,
        code: errObj.code || `HTTP_${response.status}`,
        details: errObj.details || null,
      }
    );
  }

  return payload;
}

/**
 * GET /api/health
 * Reports backend status, model service readiness, and MySQL connectivity.
 */
export async function fetchHealth() {
  return requestJson('/api/health', { method: 'GET' });
}

/**
 * GET /api/models
 * Returns finalized model metadata, feature schema, and preprocessing details.
 */
export async function fetchModelInfo() {
  const res = await requestJson('/api/models', { method: 'GET' });
  if (!res || typeof res.data !== 'object' || res.data === null) {
    throw new ApiClientError(
      'Received an incomplete model metadata payload from the server.',
      { status: 502, code: 'INCOMPLETE_RESPONSE' }
    );
  }
  return res.data;
}

/**
 * POST /api/predict
 * Submits the 9 canonical physicochemical features and returns predictions
 * from Logistic Regression, SVM, and Random Forest plus history_saved status.
 *
 * @param {Record<string, number | null>} features
 */
export async function submitPrediction(features) {
  return requestJson('/api/predict', {
    method: 'POST',
    body: JSON.stringify({ features }),
  });
}

/**
 * GET /api/history?limit=...&offset=...
 * Retrieves paginated prediction history records stored in MySQL.
 */
export async function fetchPredictionHistory({ limit = 8, offset = 0 } = {}) {
  const params = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  return requestJson(`/api/history?${params.toString()}`, { method: 'GET' });
}

/**
 * GET /api/history/<record_id>
 * Retrieves full details for a single prediction history record.
 */
export async function fetchHistoryDetail(recordId) {
  const res = await requestJson(`/api/history/${encodeURIComponent(recordId)}`, {
    method: 'GET',
  });
  if (!res || typeof res.record !== 'object' || res.record === null) {
    throw new ApiClientError(
      'Received an incomplete assessment record payload from the server.',
      { status: 502, code: 'INCOMPLETE_RESPONSE' }
    );
  }
  return res.record;
}
