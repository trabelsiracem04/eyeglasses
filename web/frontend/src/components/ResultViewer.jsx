import BeforeAfterSlider from './BeforeAfterSlider'

export default function ResultViewer({ result, originalPhoto }) {
  const handleDownload = () => {
    if (!result.image_base64) return

    const link = document.createElement('a')
    link.href = result.image_base64
    link.download = `glasses-tryon-${Date.now()}.jpg`
    document.body.appendChild(link)
    link.click()
    document.body.removeChild(link)
  }

  // Get original photo as data URL for slider
  const getOriginalPhotoDataUrl = () => {
    if (originalPhoto) {
      return URL.createObjectURL(originalPhoto)
    }
    return null
  }

  return (
    <div className="space-y-6">
      {/* Header */}
      <div>
        <h2 className="text-2xl md:text-3xl font-bold text-dark flex items-center gap-2">
          <span>✨</span>
          Your Result
        </h2>
        <p className="text-sm text-gray-600 mt-1">
          Compare before and after by dragging the slider
        </p>
      </div>

      {/* Before/After Slider */}
      <div className="rounded-premium-lg overflow-hidden shadow-lg-premium border border-gold/20">
        {getOriginalPhotoDataUrl() ? (
          <BeforeAfterSlider
            beforeImage={getOriginalPhotoDataUrl()}
            afterImage={result.image_base64}
          />
        ) : (
          <img
            src={result.image_base64}
            alt="Result with glasses"
            className="w-full h-auto rounded-premium-lg"
          />
        )}
      </div>

      {/* Metadata Card */}
      {result.eye_distance && (
        <div className="bg-gradient-to-br from-gold/5 to-gold/10 border border-gold/20 rounded-premium p-4 shadow-sm-premium">
          <div className="flex items-center justify-between">
            <div>
              <p className="text-xs uppercase tracking-wide text-gold font-bold">
                Eye Distance Detected
              </p>
              <p className="text-2xl font-bold text-dark mt-1">
                {result.eye_distance} <span className="text-sm text-gray-600 font-normal">pixels</span>
              </p>
            </div>
            <div className="text-3xl">📏</div>
          </div>
        </div>
      )}

      {/* Success Message */}
      <div className="bg-gradient-to-r from-green-50 to-green-100/50 border border-green-200 rounded-premium p-4 shadow-sm-premium">
        <p className="text-sm text-green-800 text-center font-medium">
          <span className="font-bold">✓ Perfect!</span> {result.message}
        </p>
      </div>

      {/* Download Button */}
      <button
        onClick={handleDownload}
        className="
          w-full bg-gradient-to-r from-navy to-charcoal hover:from-charcoal hover:to-dark
          text-white font-bold py-4 px-6 rounded-lg transition-all duration-200
          flex items-center justify-center gap-2 shadow-md-premium hover:shadow-lg-premium
          text-lg hover:scale-105 active:scale-95
        "
      >
        <svg
          className="w-5 h-5"
          fill="none"
          stroke="currentColor"
          viewBox="0 0 24 24"
          strokeWidth={2}
        >
          <path
            strokeLinecap="round"
            strokeLinejoin="round"
            d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-4l-4 4m0 0l-4-4m4 4V4"
          />
        </svg>
        Download Your Photo
      </button>

      {/* Try Another Pair Link */}
      <button
        onClick={() => window.location.reload()}
        className="
          w-full text-gold hover:text-gold/80 font-semibold py-2 px-4
          transition-colors duration-200 text-center
        "
      >
        ← Try Another Pair
      </button>
    </div>
  )
}

