/**
 * API Client for VirtuGlass Backend
 * Handles all HTTP requests to the FastAPI backend
 */

const API_BASE = '/api'

function unwrapData(payload) {
  if (payload && typeof payload === 'object' && 'data' in payload) {
    return payload.data
  }
  return payload
}

export const api = {
  /**
   * Get all available glasses styles with their metadata and images
   */
  async getGlasses() {
    try {
      const response = await fetch(`${API_BASE}/glasses`)
      if (!response.ok) {
        throw new Error(`Failed to fetch glasses: ${response.statusText}`)
      }
      const payload = await response.json()
      return unwrapData(payload)
    } catch (error) {
      console.error('Error fetching glasses:', error)
      throw error
    }
  },

  /**
   * Get a single glasses style by ID
   */
  async getGlassesById(glassesId) {
    try {
      const response = await fetch(`${API_BASE}/glasses/${glassesId}`)
      if (!response.ok) {
        throw new Error(`Failed to fetch glasses: ${response.statusText}`)
      }
      const payload = await response.json()
      return unwrapData(payload)
    } catch (error) {
      console.error(`Error fetching glasses ${glassesId}:`, error)
      throw error
    }
  },

  /**
   * Apply glasses to an uploaded photo
   * @param {File} photoFile - Image file to process
   * @param {string} glassesId - ID of glasses style to apply
   * @returns {Object} - Result with base64 image, landmarks, eye_distance
   */
  async tryOnGlasses(photoFile, glassesId) {
    try {
      const formData = new FormData()
      formData.append('photo', photoFile)
      formData.append('glasses_id', glassesId)

      const response = await fetch(`${API_BASE}/tryon`, {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        const errorData = await response.json()
        throw new Error(errorData.detail || `Failed to process image: ${response.statusText}`)
      }

      return await response.json()
    } catch (error) {
      console.error('Error trying on glasses:', error)
      throw error
    }
  },

  /**
   * Health check endpoint
   */
  async healthCheck() {
    try {
      const response = await fetch(`${API_BASE}/../health`)
      if (!response.ok) {
        throw new Error('Health check failed')
      }
      return await response.json()
    } catch (error) {
      console.error('Health check error:', error)
      throw error
    }
  },
}

export default api
